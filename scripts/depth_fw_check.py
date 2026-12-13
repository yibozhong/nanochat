"""Single-GPU diagnostic on packed rows. No experiment tracker or persistent weights."""
import argparse
import gc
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


def check(data, enabled, microbatch):
    seed_all()
    c = ConnectionConfig(depth_fw=enabled, streams=1, window_pattern='L')
    model = build_connection_model(c).prepare(compile_blocks=True)
    opt, wd = optimizer_for(model)
    print('Starting', 'Depth FW' if enabled else 'vanilla', flush=True)

    def run(step):
        schedule(opt, step, STEPS, wd)
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = train_step(model, opt, data, step, microbatch=microbatch)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(f'{step=} {loss=:.7f} {seconds=:.4f}', flush=True)
        return loss, seconds

    warm = [run(i)[0] for i in range(2)]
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
    a = parser.parse_args()
    configure_attention('fa2')
    torch.backends.cuda.matmul.allow_tf32 = False
    data = PackedData(a.data_dir)
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, microbatch=a.microbatch)
    for enabled in (True, False):
        result['depth_fw' if enabled else 'vanilla'] = check(data, enabled, a.microbatch)
        json_write(a.out, result)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
