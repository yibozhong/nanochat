"""Matched attention timing and CUDA allocator peaks on the production training shape."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from nanochat.channel_normalized_attention import channel_attention
from nanochat.connection_experiment import configure_attention
from nanochat.flash_attention import flash_attn


def benchmark(path, query_channel=False):
    configure_attention('fa2')
    torch.manual_seed(42)
    shape = (16, 2048, 4, 128)
    q, k, v = (torch.randn(shape, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    g = (2 * torch.randn_like(v).float().sigmoid()).to(v.dtype).requires_grad_()
    dy = torch.randn_like(v)

    def flash(value):
        return flash_attn.flash_attn_func(q, k, value, causal=True, window_size=(-1, 0))

    def twice():
        return (flash(g * v).float() / flash(g).float()).to(v.dtype)

    methods = [
        ('vanilla', lambda: flash(v), (q, k, v)),
        ('two_flash', twice, (q, k, v, g)),
        ('channel_normalized', lambda: channel_attention(q, k, v, g), (q, k, v, g)),
    ]
    if query_channel:
        u = torch.randn_like(q, dtype=torch.float32).tanh().requires_grad_()
        methods = [methods[-1], ('query_channel', lambda: channel_attention(q, k, v, g, query_gate=u), (q, k, v, g, u))]
    stats = dict(
        gpu=torch.cuda.get_device_name(), dtype=str(v.dtype), shape=shape, warmups=5, repeats=15, methods={}
    )
    for label, fn, inputs in methods:
        result = {}
        for mode in ('forward', 'forward_backward'):

            def step():
                if mode == 'forward':
                    with torch.no_grad():
                        fn()
                else:
                    torch.autograd.grad(fn(), inputs, dy)

            for _ in range(stats['warmups']):
                step()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            events = []
            for _ in range(stats['repeats']):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                step()
                b.record()
                events.append((a, b))
            torch.cuda.synchronize()
            ms = median(a.elapsed_time(b) for a, b in events)
            result[mode] = dict(
                median_ms=ms,
                tokens_per_second=shape[0] * shape[1] * 1000 / ms,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                extra_peak_bytes=torch.cuda.max_memory_allocated() - base,
            )
        stats['methods'][label] = result
    path.write_text(json.dumps(stats, indent=2) + '\n')
    print('CHANNEL_KERNEL_BENCH', json.dumps(stats), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--query-channel', action='store_true')
    args = p.parse_args()
    benchmark(args.output, args.query_channel)
