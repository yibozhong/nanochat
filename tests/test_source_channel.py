"""GPU tests of per-token writer identification from recipient codes."""
from dataclasses import asdict, replace
from itertools import product

import pytest
import torch

from nanochat.connection_model import ConnectionConfig, optimizer_for, schedule
from nanochat.engine import KVCache
from nanochat.gpt import norm
from nanochat.packed_training import restore_rng, seed_all, snapshot
from nanochat.source_channel import encode, mix, weights
from test_connection_training_resume import equal_tree
from test_momentum import gpu, inputs, make  # noqa: F401


MODES = ('full', 'flat', 'direct', 'past', 'entropy', 'eight', 'plain')


def _relative(got, want, tol, key, floor=1e-6):
    assert got.shape == want.shape, key
    error = (got.double() - want.double()).norm()
    scale = want.double().norm()
    assert error <= tol * scale + floor, (key, error.item(), scale.item())


def _encode(x, queries):
    x = x.double()
    u = x / (x.square().mean(-1, keepdim=True) + .0025).sqrt()
    return 6 * ((u @ queries.double().T) / 6).tanh()


def _posterior(logits, reader, mode):
    """Probability-space FP64 BA, explicitly normalizing every input prior."""
    x = logits.double()
    if mode == 'direct':
        return x[..., reader].softmax(-1)
    if mode == 'past' and reader:
        moved = [row[..., :reader].roll(i, -1) for i, row in enumerate(x.unbind(-2))]
        x = torch.cat((torch.stack(moved, dim=-2), x[..., reader:]), dim=-1)
    channel = x.softmax(-1)
    mu = torch.full_like(x[..., 0], 1 / x.shape[-2])
    rounds = {'flat': 0, 'eight': 8}.get(mode, 4)
    for _ in range(rounds):
        marginal = (mu.unsqueeze(-1) * channel).sum(-2, keepdim=True)
        if mode == 'entropy':
            marginal = torch.full_like(marginal, 1 / 16)
        kl = (channel * (channel / marginal).log()).sum(-1)
        mu = mu * kl.exp()
        mu = mu / mu.sum(-1, keepdim=True)
    joint = mu * channel[..., reader]
    return joint / joint.sum(-1, keepdim=True)


def _mixture(values, p):
    return len(values) * (torch.stack(values, dim=-2).double() * p.double().unsqueeze(-1)).sum(-2)


@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
def test_source_codes_and_gradients(gpu, dtype):
    for width in (128, 512):
        x = torch.randn(2, 3, width, dtype=dtype, device='cuda')
        x[0, 0].zero_()
        x[0, 1] *= .002
        controls = .1 * torch.randn(16, width, device='cuda')
        args = (x.requires_grad_(), controls.requires_grad_())
        copies = tuple(a.detach().double().requires_grad_() for a in args)
        actual = encode(*args)
        expected = _encode(*copies)
        assert actual.dtype == torch.float32 and actual.abs().max() <= 6.
        _relative(actual, expected, 3e-5, width)
        g = torch.randn_like(actual)
        real = torch.autograd.grad(actual, args, g)
        ref = torch.autograd.grad(expected, copies, g.double())
        for i, (a, b) in enumerate(zip(real, ref, strict=True)):
            _relative(a, b, .012 if a.dtype == torch.bfloat16 else 1e-4, (width, i))


def test_all_reader_posteriors_and_adjoints(gpu):
    for reader in range(16):
        n = 2 + reader // 2
        scores = torch.randn(2, 3, n, 16, device='cuda')
        # Include both near-uniform and highly specialized recipient codes.
        scores[0, 0] *= .01
        scores[0, 1] = 6 * scores[0, 1].sign()
        scores.requires_grad_()
        copy = scores.detach().double().requires_grad_()
        for mode in MODES[:-1]:
            key = (n, reader, mode)
            p = weights(scores, reader, mode)
            expected = _posterior(copy, reader, mode)
            assert p.dtype == torch.float32 and p.shape == (2, 3, n), key
            assert (p >= 0).all() and (p.sum(-1) - 1).abs().max() < 5e-6, key
            _relative(p, expected, 5e-5, key)
            g = torch.randn_like(p)
            got, = torch.autograd.grad(p, scores, g)
            ref, = torch.autograd.grad(expected, copy, g.double())
            _relative(got, ref, .0005, key)
            if mode != 'direct':
                # A sender's additive offset cannot be observed through W.
                assert got.sum(-1).abs().max() < 3e-5, key


def test_uniform_channel_first_derivative(gpu):
    # At zero logits BA does not tilt the prior to first order. The
    # recipient posterior still differentiates every sender's code.
    for reader in (0, 8, 15):
        n = 2 + reader // 2
        x = torch.zeros(2, 3, n, 16, device='cuda', requires_grad=True)
        p = weights(x, reader)
        torch.testing.assert_close(n * p, torch.ones_like(p), rtol=0, atol=1e-6)
        g = torch.randn_like(p)
        actual, = torch.autograd.grad(p, x, g)
        direction = x.new_full((16,), -1 / 16)
        direction[reader] += 1
        target = ((g - g.mean(-1, keepdim=True)) / n).unsqueeze(-1) * direction
        _relative(actual, target, 2e-5, reader)


def test_balanced_codes_and_repeated_sender(gpu):
    # Mean over senders is exactly uniform. Balancing the receiver
    # marginals would leave the input prior unchanged, but BA does not.
    a = [1., 1.] + [1.9] * 7 + [.1] * 7
    b = [1., 1.] + [.1] * 7 + [1.9] * 7
    scores = torch.tensor([[a, b, tail] for tail in ([1.] * 16, a, b)],
                          device='cuda').log().unsqueeze(0)
    actual = weights(scores, 0)[0]
    expected = actual.new_tensor([[.459333, .459333, .081334],
                                  [.250636, .498728, .250636],
                                  [.498728, .250636, .250636]])
    torch.testing.assert_close(actual, expected, rtol=0, atol=4e-6)
    uniform = torch.full_like(actual, 1 / 3)
    for mode in ('flat', 'direct'):
        torch.testing.assert_close(weights(scores, 0, mode)[0], uniform)
    # All rows in the repeated-source cases have the same entropy.
    torch.testing.assert_close(weights(scores, 0, 'entropy')[0, 1:], uniform[1:])


def test_interaction_in_past_recipient_codes(gpu):
    # FFN5 has e, f1..f4 and a5. Only a5's code for the eight past
    # recipients changes. Every two-source contingency table is fixed.
    cases = []
    for use_y in (False, True):
        rows = [(x, y, z, 0, 0, (y if use_y else x) * z)
                for x, y, z in product((-1, 1), repeat=3)]
        cases.append(list(zip(*(rows + [(0,) * 6] * 8))))
    for i, j in product(range(6), repeat=2):
        assert (sorted(zip(cases[0][i], cases[0][j])) ==
                sorted(zip(cases[1][i], cases[1][j])))
    logits = (1 + .9 * torch.tensor(cases, device='cuda')).log().unsqueeze(0)
    prob = weights(logits, 8)[0]
    ratio = prob[:, 0] / prob[:, 1]
    torch.testing.assert_close(ratio, ratio.new_tensor([1.04665165, .95542772]),
                               rtol=0, atol=5e-6)
    for mode in ('entropy', 'direct', 'flat'):
        p = weights(logits, 8, mode)[0]
        torch.testing.assert_close(p[0], p[1])


@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16))
def test_mixture_and_end_to_end_gradients(gpu, dtype):
    for n, width in ((2, 128), (6, 128), (9, 512)):
        reader = 2 * n - 3
        values = tuple(torch.randn(2, 3, width, dtype=dtype, device='cuda', requires_grad=True)
                       for _ in range(n))
        controls = (.03 * torch.randn(16, width, device='cuda')).requires_grad_()
        params = (*values, controls)
        ref = tuple(x.detach().double().requires_grad_() for x in params)
        scores = torch.stack([encode(x, controls) for x in values], dim=-2)
        expected = torch.stack([_encode(x, ref[-1]) for x in ref[:-1]], dim=-2)
        p = weights(scores, reader)
        target = _posterior(expected, reader, 'full')
        h = mix(values, p)
        y = _mixture(ref[:-1], target)
        assert h.dtype == dtype
        _relative(h, y, .015 if dtype == torch.bfloat16 else 1e-4, n)
        g = torch.randn_like(h)
        # Isolate the weight derivative as well as following it back
        # through the channel and the shared query matrix.
        observed = torch.autograd.grad(h, (*params, p), g)
        wanted = torch.autograd.grad(y, (*ref, target), g.double())
        for i, (got, want) in enumerate(zip(observed, wanted, strict=True)):
            _relative(got, want, .025 if dtype == torch.bfloat16 else .0007, (n, i))


def _config():
    return ConnectionConfig(depth=8, width=128, heads=4, sequence_length=32, vocab_size=256,
                            streams=1, residual_projection_init='zero', source_channel=True)


def _perturbed(c, **kwargs):
    model = make(c, **kwargs)
    with torch.no_grad():
        model.channel_controls.normal_(std=.03)
    return model


def test_recipe_initialization_and_first_gradients(gpu):
    c = _config()
    assert ConnectionConfig.from_checkpoint(asdict(c)) == c
    legacy = asdict(c)
    del legacy['source_channel']
    plain = replace(c, source_channel=False)
    assert ConnectionConfig.from_checkpoint(legacy) == plain
    for bad in (dict(depth=6), dict(vanilla_value_embeddings=True),
                dict(residual_projection_init='normal'), dict(variant='attnres'),
                dict(attention_kernel='fla')):
        with pytest.raises(ValueError):
            replace(c, **bad)

    model = make(c, perturb=False)
    seed_all(42)
    base = make(plain, perturb=False)
    assert model.channel_mode == 'full'
    controls = model.channel_controls
    assert controls.dtype == torch.float32 and controls.shape == (16, c.width)
    assert not controls.count_nonzero()
    assert set(model.state_dict()) == set(base.state_dict()) | {'channel_controls'}
    for name, expected in base.state_dict().items():
        assert torch.equal(expected, model.state_dict()[name]), name
    opt, _ = optimizer_for(model)
    groups = [g for g in opt.param_groups if any(p is controls for p in g['params'])]
    assert len(groups) == 1 and groups[0]['kind'] == 'adamw'
    assert groups[0]['weight_decay'] == 0

    ids, labels = inputs()
    assert torch.equal(model(ids), base(ids))

    for network in (model, base):
        network(ids, labels, dense=True).backward()
    assert controls.grad is not None and controls.grad.isfinite().all()
    # n times the uniform posterior makes the direct paths exactly additive.
    for block, old in zip(model.blocks, base.blocks, strict=True):
        for branch in ('attn', 'mlp'):
            weight = getattr(block, branch).c_proj.weight
            assert not weight.count_nonzero()
            ref = getattr(old, branch).c_proj.weight.grad.float()
            assert ref.norm() > 0
            _relative(weight.grad, ref, .025, branch)


def _reference_layers(model, ids, mode):
    h = norm(model.wte(ids))
    rotary = model.cos[:, :ids.size(1)], model.sin[:, :ids.size(1)]
    history, states = [h], []

    def read(items, reader):
        codes = torch.stack([encode(v, model.channel_controls) for v in items], dim=-2)
        return mix(tuple(items), weights(codes, reader, mode))

    for b, block in enumerate(model.blocks):
        a = block.attn(norm(h), None, rotary, (-1, 0), None)
        current = read([*history, a], 2 * b)
        history.append(a + block.mlp(norm(current)))
        h = read(history, 2 * b + 1)
        states.append(h)
    return torch.stack(states, dim=2)


@torch.no_grad()
def test_controls_and_layer_readout(gpu):
    c = _config()
    model = _perturbed(c).eval()
    base = make(replace(c, source_channel=False)).eval()
    base.load_state_dict({n: p for n, p in model.state_dict().items() if n != 'channel_controls'})
    ids, _ = inputs()
    logits = {}
    for mode in MODES:
        model.channel_mode = mode
        logits[mode] = model(ids)
        assert logits[mode].isfinite().all(), mode
        if mode == 'plain':
            assert torch.equal(logits[mode], base(ids))
            continue
        expected = _reference_layers(model, ids, mode)
        end, states = model.backbone(norm(model.wte(ids)), token_ids=ids, return_layers=True)
        assert (states.float() - expected.float()).norm() < .012 * expected.float().norm(), mode
        assert torch.equal(end, states[:, :, -1]), mode
        assert torch.equal(logits[mode], model.readout(norm(end))), mode
    for mode in MODES[1:]:
        assert not torch.equal(logits['full'], logits[mode]), mode
    model.channel_mode = 'unknown'
    with pytest.raises(ValueError):
        model(ids)


@torch.no_grad()
def test_causality_batch_and_kv_cache(gpu):
    c = _config()
    model = _perturbed(c).eval()
    ids, _ = inputs()
    cache = KVCache(ids.size(0), c.heads, c.sequence_length, c.width // c.heads, c.depth,
                    'cuda', torch.bfloat16)
    changed = ids.clone()
    changed[:, 7:] = (changed[:, 7:] + 19) % c.vocab_size
    other = ids.clone()
    other[1] = (other[1] + 23) % c.vocab_size
    for mode in MODES:
        model.channel_mode = mode
        full = model(ids)
        assert torch.equal(full[:, :7], model(changed)[:, :7]), mode
        assert torch.equal(full[0], model(other)[0]), mode
        cache.reset()
        chunks = torch.cat([model(ids[:, s:t].contiguous(), kv_cache=cache)
                            for s, t in ((0, 5), (5, 6), (6, 11), (11, 16))], 1)
        assert cache.get_pos() == ids.size(1)
        assert (full - chunks).norm() < .04 * full.norm(), mode
        if mode == 'full':
            cache.reset()
            tokens = torch.cat([model(ids[:, i:i+1].contiguous(), kv_cache=cache)
                                for i in range(ids.size(1))], 1)
            assert cache.get_pos() == ids.size(1)
            assert (full - tokens).norm() < .04 * full.norm()


def test_nonzero_gradients_with_activation_checkpoint(gpu):
    c = _config()
    eager = _perturbed(c)
    checkpointed = make(c, checkpoint=True)
    checkpointed.load_state_dict(eager.state_dict())
    ids, labels = inputs()
    a = eager(ids, labels, dense=True)
    b = checkpointed(ids, labels, dense=True)
    assert a.isfinite() and torch.equal(a, b)
    a.backward()
    b.backward()
    assert (eager.channel_controls.grad.flatten(1).norm(dim=1) > 0).all()
    checked = dict(checkpointed.named_parameters())
    for name, param in eager.named_parameters():
        ref, got = param.grad, checked[name].grad
        assert ref is not None and got is not None, name
        assert ref.isfinite().all() and got.isfinite().all(), name
        scale = ref.float().norm()
        assert scale > 0 and (ref.float() - got.float()).norm() < .025 * scale, name


def test_model_optimizer_rng_and_next_update(gpu, tmp_path):
    c = _config()
    model = _perturbed(c)
    opt, wd = optimizer_for(model)
    ids, labels = inputs()
    schedule(opt, 0, 30518, wd)
    model(ids, labels, dense=True).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    path = tmp_path / 'state.pt'
    torch.save(snapshot(model, opt, 1, config=asdict(c), next_data_row=ids.size(0)), path)
    expected = torch.rand(4, device='cuda')
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['step'] == 1 and state['next_data_row'] == ids.size(0)
    restored = make(ConnectionConfig.from_checkpoint(state['config']))
    assert restored.config == c and restored.channel_mode == 'full'
    other, other_wd = optimizer_for(restored)
    restored.load_state_dict(state['model'])
    other.load_state_dict(state['optimizer'])
    equal_tree(model.state_dict(), restored.state_dict())
    equal_tree(opt.state_dict(), other.state_dict())
    restore_rng(state['rng'])
    assert torch.equal(expected, torch.rand(4, device='cuda'))
    with torch.no_grad():
        assert torch.equal(model(ids), restored(ids))

    # Use identical gradients to isolate optimizer serialization from FA2 atomics.
    model(ids, labels, dense=True).backward()
    gradients = {n: p.grad.clone() for n, p in model.named_parameters()}
    for m, o, decay in ((model, opt, wd), (restored, other, other_wd)):
        schedule(o, state['step'], 30518, decay)
        o.zero_grad(set_to_none=True)
        for n, p in m.named_parameters():
            p.grad = gradients[n].clone()
        o.step()
    equal_tree(model.state_dict(), restored.state_dict())
    equal_tree(opt.state_dict(), other.state_dict())
