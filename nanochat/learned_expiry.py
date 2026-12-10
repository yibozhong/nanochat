"""Continuous lifetimes for the medium write in additive writer expiry."""
import math
import torch
from nanochat.writer_expiry import gate_values


def duration(update, control, sites):
    # One timestamp per token and writer, shared across that writer's channel groups.
    offset = control[-1]
    if control.numel() > 1:
        u = update.float()
        rms = torch.rsqrt(.25 + u.square().mean(-1, keepdim=True))
        offset = offset + (u * control[:-1]).sum(-1, keepdim=True) * (rms / math.sqrt(u.size(-1)))
    return (4. + offset).clamp(1., float(sites)).expand(*update.shape[:-1], 1)


def parts(update, controls, clock, sites):
    a, b, _ = gate_values(update, controls)
    u = update.float().unflatten(-1, (controls.size(0), -1))
    short = (a*u).flatten(-2)
    medium = ((1-a)*b*u).flatten(-2).to(update.dtype)
    return short, medium, duration(update, clock, sites)


def reference_schedule(medium, life, slots):
    lower = life.floor()
    frac = life - lower
    return tuple(slot + medium.float()*((lower == age)*(1-frac) + (lower+1 == age)*frac)
                 for age, slot in enumerate(slots, 1))


def initial(embedding, sites):
    # Independent allocations allow retiring a slot without invalidating it in backward.
    slots = tuple(torch.empty_like(embedding, dtype=torch.float32) for _ in range(sites))
    torch._foreach_zero_(slots)
    return embedding, torch.zeros_like(embedding), torch.zeros_like(embedding, dtype=torch.float32), slots


def advance(visible, old_near, later, update, short, medium, due):
    visible = (visible.float() + update.float() - old_near.float()).to(update.dtype)
    near = (short + due).to(update.dtype)
    return visible, near, (later + medium.float() - due)


def read(visible, near, later, gains):
    if gains is None:
        return visible
    a, b = (2*gains.tanh()).unbind(0)
    return (visible.float() + a*near.float() + b*later).to(visible.dtype)


def readout(state):
    if len(state) == 5:
        return state[4]
    visible, near, later, _ = state
    return (visible.float() - near.float() - later).to(visible.dtype)


def write(block, state, update, expiry, clock, branch):
    visible, near, later, slots = state
    short, medium, life = block.duration_parts(update, expiry, clock, block.duration_sites)
    if block.duration_probe is not None:
        life = block.duration_probe(branch, life)
    if block.fast_schedule and medium.is_cuda:
        from nanochat.learned_expiry_kernel import Schedule
        slots = Schedule.apply(medium, life.contiguous(), *slots)
    else:
        slots = reference_schedule(medium, life, slots)
    visible, near, later = block.duration_advance(visible, near, later, update, short, medium, slots[0])
    return visible, near, later, slots[1:]


def block_forward(block, state, cos, sin, kv_cache, expiry, gains, clocks):
    if (block.fast_schedule and block.duration_probe is None and state[0].is_cuda
            and state[0].dtype == torch.bfloat16 and state[0].size(-1).bit_count() == 1
            and expiry.size(1).bit_count() == 1):
        from nanochat.learned_expiry_kernel import FusedDurationWrite
        q = state[4] if len(state) == 5 else state[0]
        attention = block.compiled_attention if kv_cache is None else None
        u = (attention or block.attention_branch)(q, cos, sin, kv_cache)
        v,n,l,q,*slots = FusedDurationWrite.apply(*state[:3],u.contiguous(),expiry[0],clocks[0],
                                                   gains[1],block.duration_sites,*state[3])
        u = (block.compiled_mlp or block.mlp_branch)(q)
        v,n,l,q,*slots = FusedDurationWrite.apply(v,n,l,u.contiguous(),expiry[1],clocks[1],
                                                   gains[2],block.duration_sites,*slots)
        return v,n,l,tuple(slots),q
    q = block.duration_read(*state[:3], gains[0])
    attn = block.compiled_attention if kv_cache is None else None
    u = (attn or block.attention_branch)(q, cos, sin, kv_cache)
    state = write(block, state, u, expiry[0], clocks[0], 0)
    q = block.duration_read(*state[:3], gains[1])
    return write(block, state, (block.compiled_mlp or block.mlp_branch)(q), expiry[1], clocks[1], 1)


def configure(model, compile_blocks):
    fn = (lambda f: torch.compile(f, dynamic=False, fullgraph=True)) if compile_blocks else (lambda f: f)
    part_fn, advance_fn, read_fn = fn(parts), fn(advance), fn(read)
    for block in model.blocks:
        block.duration_parts, block.duration_advance, block.duration_read = part_fn, advance_fn, read_fn
        block.duration_sites = len(model.blocks)*2
        block.fast_schedule = compile_blocks and not model.config.activation_checkpoint
        block.duration_probe = None
        if compile_blocks:
            block.compiled_attention = fn(block.attention_branch)
            block.compiled_mlp = fn(block.mlp_branch)


@torch.no_grad()
def measure_durations(model, data, microbatch):
    """Compare native spans with frozen donor spans, preserving every site's marginal exactly."""
    from nanochat.packed_training import evaluate
    sites = 2*len(model.blocks)
    chunks = [[] for _ in range(sites)]
    previous = [b.duration_probe for b in model.blocks]

    def record(site, span):
        chunks[site].append(span.detach())
        return span

    offsets = [0]*sites
    def replay(site, span):
        start = offsets[site]
        offsets[site] += span.size(0)
        return donors[site][start:offsets[site]]

    def install(callback):
        for index, block in enumerate(model.blocks):
            block.duration_probe = lambda branch, span, i=index: callback(2*i+branch, span)

    try:
        install(record)
        native, tokens = evaluate(model, data, microbatch=microbatch)
        spans = [torch.cat(items) for items in chunks]
        rows = len(data.arrays['dev'])
        assert all(s.size(0) == rows for s in spans)
        stats = []
        for site, values in enumerate(spans):
            quantiles = torch.quantile(values.flatten(), values.new_tensor([.1,.5,.9])).tolist()
            remaining = sites-site-1
            stats.append(dict(writer=site, subsequent_readers=remaining, mean=values.mean().item(),
                              std=values.std(unbiased=False).item(), q10_q50_q90=quantiles,
                              mean_observable=values.clamp(max=remaining).mean().item()))
        result = dict(mode=model.config.expiry_duration, tokens=tokens, native_ce=native, sites=stats)
        if model.config.expiry_duration == 'token':
            donors = [s.roll(rows//2, dims=0) for s in spans]
            install(replay)
            shuffled, count = evaluate(model, data, microbatch=microbatch)
            assert count == tokens and offsets == [rows]*sites
            result.update(permuted_ce=shuffled, permuted_minus_native=shuffled-native, donor_row_shift=rows//2)
        assert math.isfinite(native) and math.isfinite(result.get('permuted_ce', 0.))
        return result
    finally:
        for block, probe in zip(model.blocks, previous):
            block.duration_probe = probe
