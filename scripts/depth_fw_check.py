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
            model.fw.write = lambda state, *_: state
            frozen = model(x, y, loss_reduction='none')
            del model.fw.write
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


def check(data, enabled, microbatch, *, qo=False, serial=False):
    seed_all()
    c = ConnectionConfig(serial_fw=serial, depth_fw=enabled and not serial, depth_fw_qo=qo, streams=1, window_pattern='L')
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
    losses, times = zip(*(run(i) for i in range(2, 7)))
    peak = torch.cuda.max_memory_allocated() / 2**30
    dev, _ = evaluate(model, data, microbatch=microbatch, max_rows=microbatch)
    assert math.isfinite(dev)
    result = dict(losses=warm + list(losses), seconds=times, tokens_s=32768/statistics.median(times),
                  dev=dev, peak_gib=peak, params=sum(p.numel() for p in model.parameters()),
                  cost=model_cost(c, batch=16))
    if enabled:
        result['fw_grad_norms'] = {k: p.grad.float().norm().item() for k, p in model.fw.named_parameters()}
        assert all(math.isfinite(x) and x > 0 for x in result['fw_grad_norms'].values()), result
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'restart.pt'
            torch.save(snapshot(model, opt, 7, config=asdict(c)), path)
            continuous = run(7)[0]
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
    a = parser.parse_args()
    configure_attention('fa2')
    torch.backends.cuda.matmul.allow_tf32 = False
    data = PackedData(a.data_dir)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, microbatch=a.microbatch)
    variants = ('depth_fw_qo', 'depth_fw') if a.compare_qo else ('depth_fw', 'vanilla')
    if a.compare_serial:
        result['initialization'] = initialization_probe(data, a.microbatch)
        json_write(a.out, result)
        variants = ('serial_fw', 'depth_fw_qo')
    for variant in variants:
        result[variant] = check(data, variant != 'vanilla', a.microbatch, qo=variant == 'depth_fw_qo',
                                serial=variant == 'serial_fw')
        json_write(a.out, result)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
