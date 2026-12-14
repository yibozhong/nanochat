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


def check(data, enabled, microbatch, *, qo=False, serial=False, post=False, no_qo=False, window=0, steps=7,
          chunk=256, write_scale=1., aux_weight=0., online_weight=None, identity_qo=False, inner_optimizer='muon',
          adapter_base=None, adapter_mode='online'):
    seed_all()
    c = ConnectionConfig(post_fw=post, post_fw_no_qo=no_qo, serial_fw=serial, depth_fw=enabled and not (serial or post),
                         post_fw_adapter=bool(post and adapter_base),
                         fw_adapter_mode=adapter_mode if post else 'online',
                         depth_fw_qo=qo, streams=1, depth_fw_chunk=chunk, post_fw_write_scale=write_scale,
                         post_fw_inner_optimizer=inner_optimizer, post_fw_online_weight=online_weight,
                         post_fw_aux_weight=aux_weight, post_fw_identity_qo=identity_qo,
                         sequence_length=data.manifest["sequence_length"], attention_window=window,
                         window_pattern='S' if window else 'L')
    model = build_connection_model(c).prepare(compile_blocks=True)
    initial_ce = {}
    if adapter_base:
        from nanochat.serial_fw import load_adapter_base
        from nanochat.gpt import norm
        parent = json.loads(Path('source.json').read_text())
        load_adapter_base(model, adapter_base, data.manifest, parent)
        if c.post_fw_adapter:
            frozen_base = {k: p.detach().clone() for k, p in model.named_parameters() if not k.startswith('fw.')}
            x, _ = data.batch('dev', 0, microbatch)
            with torch.no_grad():
                original = norm(model.backbone(norm(model.wte(x)), token_ids=x))
                assert torch.equal(model.hidden(x), original)
            print('ADAPTER_VANILLA_INIT_OK', flush=True)
        else:
            # Use the adapter's CE kernel for the initialization comparison.
            # Vanilla training below still measures its native CCE path.
            from nanochat.depth_fw_ce import ntp
            with torch.no_grad():
                x, y = data.batch('train', 0, microbatch)
                losses = [ntp(model.lm_head(h), labels, None)[0]
                          for h, labels in zip(model.hidden(x).split(chunk, 1), y.split(chunk, 1))]
                initial_ce['same_kernel'] = torch.cat(losses, dim=1).mean().item()
    opt, wd = optimizer_for(model)
    print('Starting', 'Post-backbone FW' if post else 'Serial FW' if serial else 'Depth FW Q/O' if qo else 'Depth FW' if enabled else 'vanilla', flush=True)

    def run(step):
        schedule(opt, step, STEPS, wd)
        torch.cuda.synchronize()
        start = time.perf_counter()
        branch_losses = {} if aux_weight else None
        loss = train_step(model, opt, data, step, microbatch=microbatch, branch_losses=branch_losses)
        if aux_weight:
            expected = c.post_fw_online_weight*branch_losses['online'] + aux_weight*branch_losses['backbone']
            assert abs(expected.item()-loss) < 1e-5
            if step == 0:
                initial_ce.update({name: value.item() for name, value in branch_losses.items()})
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f'{step=} {loss=:.7f} {seconds=:.4f}', flush=True)
        return loss, seconds

    if post:
        attn = model.blocks[-1].attn
        if no_qo:
            assert model.fw.q_proj is model.fw.o_proj is None
            assert model.fw.controls.weight[-4:].count_nonzero().item() == 0
            pairs = ()
        else:
            pairs = ((model.fw.q_proj.weight, attn.c_q.weight), (model.fw.o_proj.weight, attn.c_proj.weight))
        for private, original in pairs:
            assert private.data_ptr() != original.data_ptr()
            expected = torch.eye(c.width, device=private.device, dtype=private.dtype) if identity_qo else original
            assert torch.equal(private, expected)
        if identity_qo:
            assert model.fw.controls.weight[-4:].count_nonzero().item() == 0
    warm = [run(0)[0]]
    if post:
        if not c.post_fw_adapter:
            assert 0 < attn.c_proj.weight.grad.norm().item() < math.inf
        first_grad = model.fw.controls.weight.grad[-4:] if no_qo or identity_qo else model.fw.o_proj.weight.grad
        assert 0 < first_grad.norm().item() < math.inf
    if serial:
        for param in (model.fw.q_proj.weight, model.fw.o_proj.weight, model.fw.controls.weight):
            assert 0 < param.grad.norm().item() < math.inf
    if qo:
        assert model.fw.o_proj.weight.grad.norm().item() > 0
    warm.append(run(1)[0])
    if post:
        for private, original in pairs:
            assert 0 < private.grad.norm().item() < math.inf
            assert not torch.equal(private, original)
            if identity_qo:
                assert not torch.equal(private, torch.eye(c.width, device=private.device, dtype=private.dtype))
        print('POST_FW_NO_QO_OK' if no_qo else 'POST_FW_PRIVATE_QO_OK', flush=True)
        if identity_qo:
            print('POST_FW_IDENTITY_INIT_OK', flush=True)
        for i, g in enumerate(model.fw.controls.weight.grad.split((12, 4, 4))):
            if c.fw_adapter_mode == 'static' and i < 2:
                assert g.count_nonzero().item() == 0
            else:
                assert 0 < g.norm().item() < math.inf
    if qo:
        assert model.fw.q_proj.weight.grad.norm().item() > 0
    torch.cuda.reset_peak_memory_stats()
    losses, times = zip(*(run(i) for i in range(2, steps)))
    peak = torch.cuda.max_memory_allocated() / 2**30
    dev, _ = evaluate(model, data, microbatch=microbatch, max_rows=None if steps > 7 else microbatch)
    assert math.isfinite(dev)
    result = dict(losses=warm + list(losses), initial_ce=initial_ce, seconds=times, tokens_s=32768/statistics.median(times),
                  dev=dev, peak_gib=peak, params=sum(p.numel() for p in model.parameters()),
                  cost=model_cost(c, batch=32768//c.sequence_length))
    if inner_optimizer == 'sgd' or c.post_fw_adapter:
        if inner_optimizer == 'sgd':
            assert result['cost']['components_forward']['fw_muon'] == 0
        # Probe the actual low-precision path after the zero read gates have opened.
        x, y = data.batch('dev', 0, microbatch)
        model.eval()
        with torch.no_grad():
            online = model(x, y, loss_reduction='none')
            frozen = model(x, y, loss_reduction='none', adapt=False)
        model.train()
        torch.testing.assert_close(online[:, :chunk], frozen[:, :chunk])
        delta = (frozen[:, chunk:] - online[:, chunk:]).abs().mean().item()
        if c.fw_adapter_mode == 'static':
            assert torch.equal(online, frozen)
            print('STATIC_NO_WRITES_OK', flush=True)
        else:
            assert 0 < delta < math.inf, delta
            result[inner_optimizer+'_mean_abs_ce_change'] = delta
            print(inner_optimizer.upper()+'_WRITE_OK', delta, flush=True)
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
    if c.post_fw_adapter:
        for name, before in frozen_base.items():
            weight = model.get_parameter(name)
            assert not weight.requires_grad and weight.grad is None and torch.equal(weight, before), name
        result['unchanged_parent'] = parent['adapter_base']
        print('FROZEN_BACKBONE_AND_LM_HEAD_OK', flush=True)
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
    parser.add_argument('--compare-post', type=int, help='Post-backbone FW vs full-attention vanilla, window 0 for full')
    parser.add_argument('--post-fw-no-qo', action='store_true')
    parser.add_argument('--post-fw-identity-qo', action='store_true')
    parser.add_argument('--fw-adapter-base')
    parser.add_argument('--fw-adapter-mode', choices=('online', 'static', 'depth'), default='online')
    parser.add_argument('--fw-chunk', type=int, default=256)
    parser.add_argument('--post-fw-write-scale', type=float, default=1.)
    parser.add_argument('--post-fw-inner-optimizer', choices=('muon', 'sgd'), default='muon')
    parser.add_argument('--post-fw-aux-weight', type=float, default=0.)
    parser.add_argument('--post-fw-online-weight', type=float)
    a = parser.parse_args()
    if (a.post_fw_no_qo or a.post_fw_identity_qo) and a.compare_post is None:
        parser.error('Post-FW projection options require --compare-post')
    compare_post = a.compare_post is not None
    window = a.compare_post if compare_post else a.compare_swa
    configure_attention('fa3' if window else 'fa2')
    torch.backends.cuda.matmul.allow_tf32 = False
    data = PackedData(a.data_dir)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, microbatch=a.microbatch)
    variants = ('depth_fw_qo', 'depth_fw') if a.compare_qo else ('depth_fw', 'vanilla')
    if a.compare_serial:
        result['initialization'] = initialization_probe(data, a.microbatch)
        json_write(a.out, result)
        variants = ('serial_fw', 'depth_fw_qo')
    if window:
        check_local_attention(window)
        variants = ('swa_depth_fw_qo', 'depth_fw_qo')
    if compare_post:
        variants = ('swa_post_fw' if window else 'post_fw', 'vanilla')
    steps = 40 if window or compare_post else 7
    result.update(window=window, context=data.manifest['sequence_length'], steps=steps)
    for variant in variants:
        local = variant.startswith('swa_')
        name = variant.removeprefix('swa_')
        print('Checking', variant, flush=True)
        result[variant] = check(data, name != 'vanilla', a.microbatch, qo=name == 'depth_fw_qo',
                                serial=name == 'serial_fw', post=name == 'post_fw',
                                no_qo=a.post_fw_no_qo and name == 'post_fw',
                                identity_qo=a.post_fw_identity_qo and name == 'post_fw',
                                chunk=a.fw_chunk if name == 'post_fw' else 256,
                                write_scale=a.post_fw_write_scale if name == 'post_fw' else 1.,
                                inner_optimizer=a.post_fw_inner_optimizer if name == 'post_fw' else 'muon',
                                aux_weight=a.post_fw_aux_weight if name == 'post_fw' else 0.,
                                online_weight=a.post_fw_online_weight if name == 'post_fw' else None,
                                adapter_base=a.fw_adapter_base, adapter_mode=a.fw_adapter_mode,
                                window=window if local else 0, steps=steps)
        json_write(a.out, result)
        gc.collect()
        torch.cuda.empty_cache()
    if compare_post:
        post, vanilla = result[variants[0]], result['vanilla']
        assert post['params'] - vanilla['params'] == post['cost']['additional_parameters']
        # The two unscaled CEs each match vanilla at initialization, even if summed.
        baseline = vanilla['initial_ce'].get('same_kernel', vanilla['losses'][0])
        for first in post['initial_ce'].values() or [post['losses'][0]]:
            assert abs(first-baseline) < 2e-5
        report = {name: dict(dev=result[name]['dev'], tokens_s=result[name]['tokens_s']) for name in variants}
        print('POST_FW_DIAGNOSTIC', json.dumps(report), flush=True)
    if a.compare_swa:
        local, full = result['swa_depth_fw_qo'], result['depth_fw_qo']
        assert local['params'] == full['params']
        assert abs(local['losses'][0]-full['losses'][0]) < 2e-5
        report = dict(local=local['dev'], full=full['dev'], gain=full['dev']-local['dev'],
                      local_tps=local['tokens_s'], full_tps=full['tokens_s'])
        print('SWA_DIAGNOSTIC', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
