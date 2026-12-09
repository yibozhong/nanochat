from dataclasses import replace

import torch

from nanochat.arc_interval import advance, bounds, initial_state, read
from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, optimizer_for
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def direct_interpolation(vertices, left, width):
    """Find the two selected points independently in each FP64 polyline."""
    grouped = torch.stack(vertices, dim=2).double().unflatten(-1, (left.size(-1), -1))
    points = grouped.permute(0, 1, 3, 2, 4)
    d = points.diff(dim=-2).norm(dim=-1) / points.size(-1)**0.5
    knots = torch.cat((torch.zeros_like(d[..., :1]), d.cumsum(-1)), dim=-1)
    total = knots[..., -1]

    def sample(fraction):
        target = fraction.double() * total
        i = (knots[..., 1:] < target.unsqueeze(-1)).sum(-1, keepdim=True).clamp(max=d.size(-1)-1)
        lo = knots.gather(-1, i)
        length = d.gather(-1, i)
        ratio = (target.unsqueeze(-1)-lo) / torch.where(length > 0, length, 1.)
        vector_index = i.unsqueeze(-1).expand(*i.shape, points.size(-1))
        start = points.gather(-2, vector_index).squeeze(-2)
        end = points.gather(-2, vector_index+1).squeeze(-2)
        return torch.lerp(start, end, ratio)

    first, raw = points[..., 0, :], points[..., -1, :]
    result = first + (sample(left+width)-sample(left)) / width.double().unsqueeze(-1)
    return torch.where((total > 0).unsqueeze(-1), result, raw).flatten(-2)


def distances(vertices, groups):
    cumulative = vertices[0].new_zeros((*vertices[0].shape[:-1], groups))
    knots = [cumulative]
    for start, end in zip(vertices, vertices[1:]):
        u = (end-start).unflatten(-1, (groups, -1))
        cumulative = cumulative + u.norm(dim=-1) / u.size(-1)**0.5
        knots.append(cumulative)
    return tuple(knots)


def test_overlap_and_control_vjp_against_fp64_interpolation(gpu):
    vertices = tuple(torch.randn(2, 7, 32, device='cuda').requires_grad_() for _ in range(6))
    ctrl = (0.25*torch.randn(4, 2, 9, device='cuda')).requires_grad_()
    left, width = bounds(vertices[-1], ctrl)
    actual = read(vertices, distances(vertices, 4), left, width)
    expected = direct_interpolation(vertices, left, width)
    torch.testing.assert_close(actual.double(), expected, rtol=5e-5, atol=5e-6)
    upstream = torch.randn_like(actual)
    args = (*vertices, ctrl)
    got = torch.autograd.grad((actual*upstream).sum(), args, retain_graph=True)
    want = torch.autograd.grad((expected*upstream).sum(), args)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=3e-5)


def test_subdivision_whole_interval_and_zero_paths(gpu):
    vertices = tuple(torch.randn(2, 5, 32, device='cuda') for _ in range(5))
    left = torch.full((2, 5, 4), .17, device='cuda')
    width = torch.full_like(left, .66)
    def eval_path(points, first=left, span=width):
        return read(points, distances(points, 4), first, span)
    duplicate = vertices[:2] + (vertices[1], torch.lerp(vertices[1], vertices[2], .4)) + vertices[2:]
    torch.testing.assert_close(eval_path(vertices), eval_path(duplicate), rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(eval_path(vertices, left*0, torch.ones_like(width)), vertices[-1], rtol=5e-6, atol=2e-6)
    h = vertices[0].requires_grad_()
    zero = torch.zeros_like(h, requires_grad=True)
    controls = torch.zeros(4, 2, 9, device='cuda', requires_grad=True)
    first = advance(initial_state(h, 4), zero, None)
    out = advance(first, zero, controls)[0]
    assert torch.equal(out, h)
    dh, du, dc = torch.autograd.grad(out.sum(), (h, zero, controls))
    assert torch.equal(dh, torch.ones_like(h)) and torch.equal(du, torch.full_like(h, 2))
    assert torch.equal(dc, torch.zeros_like(controls))


def test_decoder_parameters_causality_and_cache(gpu):
    cfg = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    parent = make(cfg, perturb=False)
    seed_all(42)
    model = make(replace(cfg, arc_interval=True), perturb=False)
    ids, labels = inputs()
    with torch.no_grad():
        for name, value in parent.named_parameters():
            assert torch.equal(model.get_parameter(name), value)
        assert torch.equal(model(ids), parent(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        model.arc_controls.normal_(std=.12)
        logits = model(ids)
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:]+7) % cfg.vocab_size
        assert torch.equal(model(changed)[:, :8], logits[:, :8])
        cache = KVCache(2, cfg.heads, 32, cfg.width//cfg.heads, cfg.depth, 'cuda', torch.bfloat16)
        decoded = torch.cat([model(ids[:, lo:hi].contiguous(), kv_cache=cache)
                             for lo, hi in ((0, 7), (7, 8), (8, 16))], dim=1)
        assert cache.get_pos() == ids.size(1) and (decoded-logits).norm() < .025*logits.norm()
    assert not model.value_embeds and all(b.attn.ve_gate is None for b in model.blocks)
    extra = sum(p.numel() for p in model.parameters())-sum(p.numel() for p in parent.parameters())
    assert model_cost(model.config)['additional_parameters'] == extra == 2*(2*cfg.depth-1)*(cfg.width+cfg.heads)
    opt, _ = optimizer_for(model)
    group, = [g for g in opt.param_groups if any(p is model.arc_controls for p in g['params'])]
    assert group['kind'] == 'adamw' and group['weight_decay'] == 0
    model(ids, labels).backward()
    grad = model.arc_controls.grad
    assert torch.isfinite(grad).all() and grad.abs().sum((1, 2, 3)).min() > 0


def test_fused_read_matches_overlap_for_duplicate_knots_and_partial_tiles(gpu):
    from nanochat.arc_interval import overlap_read

    for dtype in (torch.float32, torch.bfloat16):
        xs = tuple(torch.randn(1, 7, 30, device='cuda', dtype=dtype).requires_grad_() for _ in range(4))
        # Three groups of width ten, 21 rows. Duplicate a vertex between knots.
        vertices = (xs[0], xs[1], xs[1], xs[2], xs[3])
        knots = distances(tuple(x.float() for x in vertices), 3)
        left = torch.full((1, 7, 3), .13, device='cuda', requires_grad=True)
        width = torch.full_like(left, .64, requires_grad=True)
        got = read(vertices, knots, left, width)
        want = overlap_read(vertices, knots, left, width)
        torch.testing.assert_close(got.float(), want.float(), rtol=.008, atol=.002)
        grad = torch.randn_like(got).float()
        args = (*xs, left, width)
        g_out = torch.autograd.grad((got.float()*grad).sum(), args, retain_graph=True)
        w_out = torch.autograd.grad((want.float()*grad).sum(), args)
        for gv, wv in zip(g_out, w_out):
            if dtype==torch.float32:
                torch.testing.assert_close(gv, wv, rtol=1e-4, atol=3e-5)
            else:
                assert (gv.float()-wv.float()).norm() < .025*wv.float().norm()+1e-5
