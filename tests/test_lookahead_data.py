"""Reference freshness, bounded prefetch, and the actual next-batch effect of a MuonAdamW step."""
from collections import defaultdict
import copy
import json
import os
from pathlib import Path

import pytest
import torch

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for, schedule
from nanochat.data_optimization import LookaheadDataOptimization, PROBE_RADIUS
from nanochat.packed_training import PackedData, evaluate, seed_all, train_step
from test_historical_data import SmoothNTP


class CountingData:
    def __init__(self, source):
        self.source = source
        self.starts = []

    def batch(self, split, start, n):
        self.starts.append(start)
        return self.source(split, start, n)


def test_fresh_reference_and_prefetch_boundaries():
    seed_all(42)
    model = SmoothNTP().cuda()
    ids = torch.randint(0, 11, (12, 5), device='cuda')
    def batch(split, start, n):
        assert split == 'train' and start + n <= len(ids)
        part = ids[start:start+n]
        return part[:, :-1], part[:, 1:]
    data = CountingData(batch)
    class TraceLookahead(LookaheadDataOptimization):
        def probes(self, model, reference, radius=PROBE_RADIUS):
            return reference
    lookahead = TraceLookahead(.1, 3)
    for step in range(3):
        old_weights = {n: p.clone() for n, p in model.named_parameters()}
        prefetched = lookahead.cached_batch
        current, ref = lookahead.prepare_step(model, data, step, 4, 2)
        assert torch.equal(current[0], ids[step*4:(step+1)*4, :-1])
        if prefetched is not None:
            assert current is prefetched
        if step < 2:
            following = batch('train', (step+1)*4, 4)
            gradients = torch.autograd.grad(model(*following), tuple(model.parameters()))
            for (name, p), expected in zip(model.named_parameters(), gradients, strict=True):
                torch.testing.assert_close(ref[name], expected, atol=1e-6, rtol=1e-5)
                assert not ref[name].requires_grad and p.grad is None and torch.equal(p, old_weights[name])
            # A fresh instance at the checkpoint's data index recomputes the same reference.
            resumed = TraceLookahead(.1, 3)
            again, restored = resumed.prepare_step(model, CountingData(batch), step, 4, 2)
            assert torch.equal(again[1], current[1]) and all(torch.equal(restored[k], ref[k]) for k in ref)
        else:
            assert ref is None and lookahead.cached_batch is None
        with torch.no_grad():
            model.head.weight.mul_(.5)
    assert data.starts == [0, 4, 8]
    single = CountingData(batch)
    assert TraceLookahead(.1, 1).prepare_step(model, single, 0, 4, 2)[1] is None and single.starts == [0]


def test_actual_optimizer_and_next_clean_batch():
    if not Path('../data/manifest.json').exists():
        pytest.skip('Requires the allocated GPU and the paired packed data')
    source = json.loads(Path('source.json').read_text())
    strength = source['lookahead_strength']
    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    configure_attention('fa2')
    config = ConnectionConfig(streams=1, window_pattern='L', residual_projection_init='zero')
    model = ConnectionModel(config).prepare(compile_blocks=True)
    trial = ConnectionModel(config).prepare(compile_blocks=True)
    opt, decay = optimizer_for(model)
    clean_opt, _ = optimizer_for(trial)
    data = PackedData('../data')
    counted = CountingData(data.batch)
    # The diagnostic draws references through batch 49 to measure updates 41–48.
    lookahead = LookaheadDataOptimization(strength, 49)
    # Sample existing warm steps on the CUDA stream; no extra model evaluations.
    samples = defaultdict(list)
    def timed(name, fn):
        def run(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            value = fn(*args, **kwargs)
            end.record()
            samples[name].append((start, end))
            return value
        return run
    records = []
    for step in range(48):
        schedule(opt, step, source['schedule_steps'], decay)
        if 0 < step < 40:
            measured = 15 <= step < 35
            if step == 15:
                for name in ('reference_gradient', 'probes', 'perturbation'):
                    setattr(lookahead, name, timed(name, getattr(lookahead, name)))
            if step == 35:
                for name in ('reference_gradient', 'probes', 'perturbation'):
                    delattr(lookahead, name)
            update = timed('total', train_step) if measured else train_step
            update(model, opt, counted, step, lookahead=lookahead)
            continue
        x, y = data.batch('train', step*16, 16)
        nx, ny = data.batch('train', (step+1)*16, 16)
        reference = torch.autograd.grad(model(nx, ny), tuple(model.parameters()))
        def capture(which):
            def remember(optimizer, args, kwargs):
                dot = torch.stack([(p.grad.float()*g.float()).sum() for p,g in zip(which.parameters(), reference, strict=True)]).sum()
                captured.append(dot.item())
            return remember
        captured = []
        if step == 0:
            versions = {name: p._version for name, p in model.named_parameters()}
            aligned = lookahead.reference_gradient(model, (nx, ny), 16)
            emb = model.wte(x).detach()
            delta = lookahead.perturbation(model, x, y, emb, lookahead.probes(model, aligned))
            half = lookahead.perturbation(model, x, y, emb, lookahead.probes(model, aligned, radius=PROBE_RADIUS/2))
            cosine = torch.nn.functional.cosine_similarity(delta.flatten(1), half.flatten(1)).mean().item()
            assert cosine > .8 and not delta.requires_grad
            dims = (-2, -1)
            ratio = ((emb.float()+delta).to(emb.dtype).float()-emb.float()).norm(dim=dims)/emb.float().norm(dim=dims)
            torch.testing.assert_close(ratio, torch.full_like(ratio, strength), atol=.002, rtol=0)
            assert versions == {name:p._version for name,p in model.named_parameters()} and not opt.state
            assert all(p.grad is None for p in model.parameters())
            first_direction = dict(half_radius_cosine=cosine, applied_relative_norm=ratio.mean().item())
        trial.load_state_dict(model.state_dict())
        clean_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        with torch.no_grad():
            before = model(nx, ny).item()
        with clean_opt.register_step_pre_hook(capture(trial)):
            train_step(trial, clean_opt, data, step)
        with opt.register_step_pre_hook(capture(model)):
            train_step(model, opt, counted, step, lookahead=lookahead)
        with torch.no_grad():
            base_after, look_after = trial(nx, ny).item(), model(nx, ny).item()
        row = dict(step=step+1, reference_dot_clean=captured[0], reference_dot_lookahead=captured[1],
                   next_before=before, next_after_clean=base_after, next_after_lookahead=look_after,
                   dev_after_clean=evaluate(trial,data)[0], dev_after_lookahead=evaluate(model,data)[0])
        records.append(row)
    assert counted.starts == list(range(0, 49*16, 16))
    assert records[0]['reference_dot_lookahead'] > records[0]['reference_dot_clean']
    assert all(torch.isfinite(torch.tensor(list(r.values()))).all() for r in records)
    torch.cuda.synchronize()
    assert all(len(pairs) == 20 for pairs in samples.values())
    ms = {name: sum(start.elapsed_time(end) for start, end in pairs)/len(pairs) for name, pairs in samples.items()}
    ms['current_ntp_optimizer_and_other'] = ms['total'] - sum(ms[name] for name in ('reference_gradient','probes','perturbation'))
    result = dict(direction=first_direction, updates=records, gpu=torch.cuda.get_device_name(), mean_gpu_ms=ms)
    print('LOOKAHEAD_ACTUAL_UPDATES', json.dumps(result), flush=True)
    if path := os.getenv('LOOKAHEAD_GATE_JSON'):
        Path(path).write_text(json.dumps(result, indent=2)+'\n')
