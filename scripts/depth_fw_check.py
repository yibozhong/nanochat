"""Single-GPU diagnostic on packed rows. No experiment tracker or persistent weights."""
import argparse
import gc
import json
import math
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.experiment_logging import STEPS
from nanochat.connection_cost import model_cost
from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, build_connection_model, optimizer_for, schedule
from nanochat.packed_training import PackedData, seed_all, evaluate, train_step, snapshot, restore_rng, json_write


@torch.no_grad()
def initialization_probe(data, microbatch):
    """Same rows and random directions. No optimizer steps or saved model state."""
    x, y = data.batch('train', 0, microbatch)
    result = {}
    for name in ('serial', 'depth_qo'):
        seed_all()
        c = ConnectionConfig(serial_fw=name == 'serial', depth_fw_qo=name == 'depth_qo',
                             streams=1, window_pattern='L')
        model = build_connection_model(c).prepare().eval()
        if name == 'serial':
            output = model.fw.o_proj.weight.clone()
        else:
            assert model.fw.o_proj.weight.count_nonzero().item() == 0
        head = model.lm_head.weight.clone()
        for factor in (1, 20):
            model.lm_head.weight.copy_(head * factor)
            model.fw.o_proj.weight.zero_()
            off = model(x, y).item()
            model.fw.o_proj.weight.copy_(output)
            # Preserve chunk boundaries and the full FW read while skipping writes.
            frozen = model(x, y, loss_reduction='none', adapt=False)
            online = model(x, y, loss_reduction='none')
            torch.testing.assert_close(online[:, :256], frozen[:, :256], atol=0, rtol=0)
            key = f'{name}_lm_{factor*.001:g}'
            assert all(math.isfinite(v) for v in (off, frozen.mean().item(), online.mean().item()))
            result[key] = dict(off=off, frozen=frozen.mean().item(), online=online.mean().item(),
                               gain_vs_off=off-online.mean().item(),
                               gain_vs_frozen=(frozen-online).mean().item(),
                               chunk_gains=(frozen-online).view(microbatch, -1, 256).mean((0, 2)).tolist())
        del model
    print('SERIAL_INIT', json.dumps(result), flush=True)
    return result


def check_local_attention(window):
    # Use the actual Hopper kernel, including its backward. Probe a query just
    # beyond the window and verify that the first excluded key has no influence.
    from nanochat.flash_attention import flash_attn
    seed_all()
    length = window + 13
    q, k, v = [torch.randn(1, length, 2, 128, device='cuda', dtype=torch.bfloat16,
                           requires_grad=True) for _ in range(3)]
    actual = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(window-1, 0))
    pos = torch.arange(length, device='cuda')
    gap = pos[:, None] - pos[None, :]
    qf, kf, vf = (x.transpose(1, 2).float() for x in (q, k, v))
    logits = (qf @ kf.mT) / math.sqrt(128)
    scores = logits.masked_fill((gap < 0) | (gap >= window), -math.inf).softmax(-1)
    reference = (scores @ vf).transpose(1, 2)
    torch.testing.assert_close(actual.float(), reference, atol=.015, rtol=.02)
    grad = torch.zeros_like(actual)
    grad[:, window+1] = 1
    for got, want in zip(torch.autograd.grad(actual, (q,k,v), grad),
                         torch.autograd.grad(reference, (q,k,v), grad.float())):
        torch.testing.assert_close(got.float(), want.float(), atol=.015, rtol=.03)
        assert got[:, :2].count_nonzero() == 0 and got[:, window+2:].count_nonzero() == 0
    assert got[:, 2].norm() > 0
    print('SWA_MASK_OK', window, flush=True)


def check(data, enabled, microbatch, *, qo=False, serial=False, window=0, steps=7):
    seed_all()
    c = ConnectionConfig(serial_fw=serial, depth_fw=enabled and not serial, depth_fw_qo=qo, streams=1,
                         sequence_length=data.context_length, attention_window=window,
                         window_pattern='S' if window else 'L')
    model = build_connection_model(c).prepare(compile_blocks=True)
    opt, wd = optimizer_for(model)
    print('Starting', 'Serial FW' if serial else 'Depth FW Q/O' if qo else 'Depth FW' if enabled else 'vanilla', flush=True)

    def run(step):
        schedule(opt, step, STEPS, wd)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = train_step(model, opt, data, step, microbatch=microbatch)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f'{step=} {loss=:.7f} {seconds=:.4f}', flush=True)
        return loss, seconds

    warm = [run(0)[0]]
    if serial:
        for param in (model.fw.q_proj.weight, model.fw.o_proj.weight, model.fw.controls.weight):
            assert 0 < param.grad.norm().item() < math.inf
    if qo:
        assert model.fw.o_proj.weight.grad.norm().item() > 0
    warm.append(run(1)[0])
    if qo:
        assert model.fw.q_proj.weight.grad.norm().item() > 0
    torch.cuda.reset_peak_memory_stats()
    losses, times = zip(*(run(i) for i in range(2, steps)))
    peak = torch.cuda.max_memory_allocated() / 2**30
    dev, _ = evaluate(model, data, microbatch=microbatch, max_rows=None if steps > 7 else microbatch)
    assert math.isfinite(dev)
    result = dict(losses=warm + list(losses), seconds=times, tokens_s=32768/statistics.median(times),
                  dev=dev, peak_gib=peak, params=sum(p.numel() for p in model.parameters()),
                  cost=model_cost(c, batch=32768//c.sequence_length))
    if enabled:
        result['fw_grad_norms'] = {k: p.grad.float().norm().item() for k, p in model.fw.named_parameters()}
        assert all(math.isfinite(x) and x > 0 for x in result['fw_grad_norms'].values()), result
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'restart.pt'
            torch.save(snapshot(model, opt, steps, config=asdict(c)), path)
            continuous = run(steps)[0]
            saved = torch.load(path, weights_only=False, map_location='cpu')
            assert asdict(ConnectionConfig.from_checkpoint(saved['config'])) == asdict(c)
            model.load_state_dict(saved['model'])
            opt.load_state_dict(saved['optimizer'])
            restore_rng(saved['rng'])
            replay = run(saved['step'])[0]
            assert abs(continuous-replay) < 1e-5, (continuous, replay)
            result.update(continuous=continuous, resumed=replay)
    print('Result', result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data-dir', default='../data')
    parser.add_argument('--microbatch', type=int, default=16)
    parser.add_argument('--compare-qo', action='store_true',
                        help='Compare private Q/O with the original depth FW')
    parser.add_argument('--compare-serial', action='store_true',
                        help='Probe initialization and compare serial FW with depth FW Q/O')
    parser.add_argument('--compare-swa', type=int, default=0, help='All layers use this many keys, including self')
    parser.add_argument('--pair-packed-rows', action='store_true')
    a = parser.parse_args()
    configure_attention('fa3' if a.compare_swa else 'fa2')
    torch.backends.cuda.matmul.allow_tf32 = False
    data = PackedData(a.data_dir, pair_rows=a.pair_packed_rows)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, microbatch=a.microbatch)
    variants = ('depth_fw_qo', 'depth_fw') if a.compare_qo else ('depth_fw', 'vanilla')
    if a.compare_serial:
        result['initialization'] = initialization_probe(data, a.microbatch)
        json_write(a.out, result)
        variants = ('serial_fw', 'depth_fw_qo')
    if a.compare_swa:
        check_local_attention(a.compare_swa)
        variants = ('swa_vanilla', 'swa_depth_fw_qo', 'vanilla', 'depth_fw_qo')
        result.update(window=a.compare_swa, context=data.context_length, steps=40)
    for variant in variants:
        local = variant.startswith('swa_')
        name = variant.removeprefix('swa_')
        print('Checking', variant, flush=True)
        result[variant] = check(data, name != 'vanilla', a.microbatch, qo=name == 'depth_fw_qo',
                                serial=name == 'serial_fw', window=a.compare_swa if local else 0,
                                steps=40 if a.compare_swa else 7)
        json_write(a.out, result)
        gc.collect()
        torch.cuda.empty_cache()
    if a.compare_swa:
        controls = {}
        for prefix in ('swa_', ''):
            base, fw = result[prefix+'vanilla'], result[prefix+'depth_fw_qo']
            assert abs(base['losses'][0]-fw['losses'][0]) < 2e-5
            controls[prefix or 'full'] = dict(vanilla=base['dev'], fw=fw['dev'],
                    gain=base['dev']-fw['dev'], vanilla_tps=base['tokens_s'], fw_tps=fw['tokens_s'])
        print('SWA_DIAGNOSTIC', json.dumps(controls), flush=True)


if __name__ == '__main__':
    main()
