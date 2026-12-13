"""BF16 batched GEMMs used by the post-backbone fast weights, no model or dataset."""
import argparse
import json
import shutil
import statistics
from pathlib import Path

import torch


def operands(batch, rows, width, hidden, op):
    def rand(m, n):
        return torch.randn(batch, m, n, device='cuda', dtype=torch.bfloat16)

    if op == 'gate_up':
        return rand(rows, width), rand(2 * hidden, width).mT
    if op == 'down':
        return rand(rows, hidden), rand(width, hidden).mT
    if op == 'write':
        return rand(rows, hidden).mT, rand(rows, width)
    return rand(rows, width), rand(hidden, width).mT


def measure(batch, rows, width, hidden, op, single=False):
    a, b = operands(batch, rows, width, hidden, op)
    m, k, n = a.size(1), a.size(2), b.size(2)
    out = a.new_empty(batch, m, n)
    if single:
        torch.cuda.cudart().cudaProfilerStart()
        torch.bmm(a, b, out=out)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    for _ in range(20):
        torch.bmm(a, b, out=out)
    # Capture each group to remove submission overhead. These are warm-cache timings.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            torch.bmm(a, b, out=out)
    times = []
    for _ in range(11):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 20)
    assert torch.isfinite(out).all()
    us = statistics.median(times)
    ops = 2 * batch * m * k * n
    # Compulsory traffic model, not measured HBM traffic.
    nbytes = (a.numel() + b.numel() + out.numel()) * a.element_size()
    return dict(op=op, batch=batch, rows=rows, mnk=[m, n, k],
                flops=ops, min_bytes=nbytes, model_ai=ops / nbytes,
                median_us=us, tflops=ops / us / 1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-single', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('depth-fw-ai.json'))
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.profile_single:
        measure(16, 2048, 512, 1344, 'gate', single=True)
        return
    device = torch.cuda.get_device_properties(0)
    print(device, flush=True)
    runs = []
    for batch in (4, 16):
        for rows in (256, 2048, 4096):
            for op in ('gate', 'gate_up', 'down', 'write'):
                test = measure(batch, rows, 512, 1344, op)
                print(json.dumps(test), flush=True)
                runs.append(test)
    args.output.write_text(json.dumps(dict(device=device.name, torch=torch.__version__,
        cuda=torch.version.cuda, ncu=shutil.which('ncu'), runs=runs), indent=2) + '\n')


if __name__ == '__main__':
    main()
