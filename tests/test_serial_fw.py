"""Independent unrolled reference for the single-site 700M-style E2E memory."""
import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, build_connection_model, optimizer_for
from nanochat.depth_fw import _NS
from nanochat.engine import KVCache
from nanochat.gpt import norm


def small_model(*, post=False, **kwargs):
    torch.manual_seed(42)
    kwargs.setdefault('attention_window', 3 if post else 0)
    c = ConnectionConfig(width=16, depth=3, heads=2, vocab_size=31, sequence_length=8,
                         post_fw=post, serial_fw=not post, depth_fw_chunk=2, **kwargs)
    return build_connection_model(c).double()


def reference(model, ids, labels):
    fw = model.fw
    depth = model.config.fw_adapter_mode == 'depth'
    x = norm(model.wte(ids))
    cos, sin = model.cos[:, :ids.size(1)], model.sin[:, :ids.size(1)]
    layers = []
    for block in model.blocks[:-1]:
        x = block(x, cos, sin)
        if depth:
            layers.append(norm(x))
    final = model.blocks[-1]
    x = x + final.attention_branch(x, cos, sin)
    post = model.config.post_fw
    if post:
        x = x + final.mlp(norm(x))
    adapter = model.config.post_fw_adapter
    if adapter:
        x = norm(x)
    pre = x * fw.in_gain if adapter else F.rms_norm(x, (16,), fw.in_gain, 1e-6)
    if depth:
        pre = torch.stack([*layers, x], dim=2) * fw.in_gain
    controls = fw.controls(pre)
    rates = F.softplus(controls[..., :12].view(*pre.shape[:-1], 4, 3) + math.log(math.expm1(.001)))
    beta = controls[..., 12:16].sigmoid()
    query = pre if model.config.post_fw_no_qo else fw.q_proj(pre)
    q = F.silu(query*fw.scale + fw.shift).view(*pre.shape[:-1], 4, 4)
    q = q / (q.norm(dim=-1, keepdim=True)+1e-5)
    if not post:
        q = q * math.sqrt(4/192)
    angle = torch.outer(torch.arange(ids.size(1)).float(), 1/(1e6**(torch.arange(0, 16, 2).float()/16)))
    if depth:
        angle = angle.unsqueeze(1)
    a, b = q.flatten(-2).chunk(2, -1)
    q = torch.cat((a*angle.cos()-b*angle.sin(), b*angle.cos()+a*angle.sin()), -1).view_as(q)
    seeds = [l@r + .5*torch.eye(16 if post else 32, 4, dtype=x.dtype) for l, r in zip(fw.left, fw.right)]
    result = []
    for row in range(len(ids)):
        w = master = [[seeds[2*h], fw.down[h], seeds[2*h+1]] for h in range(4)]
        momentum = [[0.]*3 for _ in range(4)]
        losses = []
        for i in range(0, ids.size(1), 2):
            s = slice(i, i+2)
            raw = []
            for h, (gate, down, up) in enumerate(w):
                z = q[row, s, ..., h, :]
                raw.append(F.linear(F.silu(F.linear(z, gate)) * F.linear(z, up), down))
            mem = F.rms_norm(torch.stack(raw, -2), (4,), fw.out_gain, 1e-5)
            if post:
                if depth:
                    keys = F.rms_norm(mem.flatten(-2), (16,), eps=1e-6)
                    weights = (keys @ fw.depth_query).softmax(-1)
                    mem = torch.einsum('tl,tlhd->thd', weights, mem)
                gate = controls[row, s, -1, 16:] if depth else controls[row, s, 16:]
                gated = mem * F.silu(gate).unsqueeze(-1)
                delta = gated.flatten(1)
                z = x[row, s] + (delta if model.config.post_fw_no_qo else fw.o_proj(delta))
            else:
                z = x[row, s] + fw.o_proj(mem.flatten(1))
                z = z + final.mlp(norm(z))
            # Explicitly evaluate both logit branches in the adapter oracle.
            raw_logits = (model.lm_head(x[row, s]) + model.lm_head(fw.o_proj(delta))
                          if adapter else model.lm_head(norm(z)))
            logits = 15 * torch.tanh(raw_logits / 15)
            losses.append(F.cross_entropy(logits, labels[row, s], reduction='none'))
            if i+2 >= ids.size(1):
                break
            if model.config.fw_adapter_mode == 'static':
                continue
            inner = F.cross_entropy(logits, ids[row, i+1:i+3])
            dy = torch.autograd.grad(inner, raw, create_graph=True)
            new_w, new_master = [], []
            for h in range(4):
                new_w.append([])
                new_master.append([])
                for j in range(3):
                    g, = torch.autograd.grad(raw[h], w[h][j], dy[h]*rates[row, s, ..., h, j:j+1],
                                             create_graph=True)
                    momentum[h][j] = beta[row, s, ..., h].mean()*momentum[h][j] - g
                    u = momentum[h][j] if j == 1 else momentum[h][j].T
                    if model.config.post_fw_inner_optimizer == 'muon':
                        u = u / (u.norm()+1e-7)
                        for ca, cb, cc in _NS:
                            p = u @ u.T
                            u = ca*u + (cb*p + cc*p@p)@u
                    m = master[h][j] + model.config.post_fw_write_scale * (u if j == 1 else u.T)
                    new_master[h].append(m)
                    new_w[h].append(m/(m.norm(dim=1, keepdim=True)+1e-5)*w[h][j].norm(dim=1, keepdim=True))
            master, w = new_master, new_w
        result.append(torch.cat(losses))
    return torch.stack(result)


@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('post,no_qo,scale,inner', [(False, False, 1., 'muon'), (True, False, 1., 'muon'),
                                                 (True, True, 1., 'muon'), (True, True, .5, 'muon'),
                                                 (True, False, 1000., 'sgd')])
def test_serial_meta_gradients(recompute, post, no_qo, scale, inner):
    model = small_model(post=post, post_fw_no_qo=no_qo, post_fw_write_scale=scale,
                        post_fw_inner_optimizer=inner,
                        attention_window=3 if post and not no_qo else 0,
                        activation_checkpoint=recompute, residual_projection_init='normal')
    with torch.no_grad():
        model.lm_head.weight.normal_(std=.2)
        model.blocks[-1].mlp.c_proj.weight.normal_(std=.1)
        if no_qo:
            model.fw.controls.weight[-4:].normal_(std=.1)
        elif post:
            # Give the projections distinct values before checking the VJP.
            model.fw.q_proj.weight.normal_(std=.2)
            model.fw.o_proj.weight.normal_(std=.1)
            model.fw.controls.bias.normal_(std=.2)
    x = torch.randint(31, (2, 5))
    y = torch.randint(31, x.shape)
    y[:, :4] = -100  # Supervision only after both differentiable writes.
    actual = model(x, y, loss_reduction='none')
    expected = reference(model, x, y)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    params = list(model.parameters())
    grads = torch.autograd.grad(actual.sum(), params)
    oracle = torch.autograd.grad(expected.sum(), params)
    for (name, _), g, ref in zip(model.named_parameters(), grads, oracle):
        torch.testing.assert_close(g, ref, atol=1e-8, rtol=1e-7, msg=lambda m: name + ' ' + m)
        if name in ('fw.controls.weight', 'fw.q_proj.weight', 'fw.o_proj.weight',
                    'blocks.2.mlp.c_proj.weight'):
            assert g.abs().sum() > 0


@pytest.mark.parametrize('mode', ['online', 'static', 'depth'])
def test_frozen_adapter_matches_parallel_logits_and_future_gradients(tmp_path, mode, monkeypatch):
    from dataclasses import asdict
    from nanochat.serial_fw import load_adapter_base
    c = ConnectionConfig(width=16, depth=3, heads=2, vocab_size=31, sequence_length=8,
                         residual_projection_init='normal')
    torch.manual_seed(11)
    parent = build_connection_model(c).double().eval()
    with torch.no_grad():
        parent.lm_head.weight.normal_(std=.2)
    path = tmp_path/'vanilla.pt'
    torch.save(dict(config=asdict(c), model=parent.state_dict(), data_manifest={}, step=3, run_id='base'), path)
    def attach():
        model = small_model(post=True, attention_window=0, post_fw_identity_qo=True, post_fw_adapter=True,
                            fw_adapter_mode=mode)
        load_adapter_base(model, path, {}, dict(adapter_base='base', adapter_base_step=3))
        return model
    model = attach()
    opt, _ = optimizer_for(model)
    cost = model_cost(model.config, batch=2)
    assert cost['additional_parameters'] == sum(p.numel() for p in model.fw.parameters())
    if mode == 'static':
        monkeypatch.setattr(model.fw, 'write', lambda *_: pytest.fail('Unexpected static write'))
        assert all(cost['components_forward'][key] == 0 for key in ('fw_vjp', 'fw_muon', 'inner_head_vjp'))
    if mode == 'depth':
        assert cost['components_forward']['fw_q'] == c.depth*cost['components_forward']['fw_o']
    assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in model.fw.parameters()}
    assert all(p.requires_grad == name.startswith('fw.') for name, p in model.named_parameters())
    x = torch.randint(31, (2, 8))
    labels = x.roll(-1, 1)
    labels[:, :6] = -100
    with torch.no_grad():
        torch.testing.assert_close(model.hidden(x), parent.hidden(x), rtol=0, atol=0)
        model.fw.controls.weight[-4:].normal_(std=.15)
        model.fw.o_proj.weight.normal_(std=.2)
    actual = model(x, labels, loss_reduction='none')
    expected = reference(model, x, labels)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    params = list(model.fw.parameters())
    ref = torch.autograd.grad(expected.sum(), params)
    actual.sum().backward()
    for p, grad in zip(params, ref):
        torch.testing.assert_close(p.grad, grad, atol=1e-8, rtol=1e-7)
    rates, decay, read = model.fw.controls.weight.grad.split((12, 4, 4))
    assert read.norm() > 0
    if mode == 'static':
        assert rates.count_nonzero() == decay.count_nonzero() == 0
    else:
        assert rates.norm() > 0 and decay.norm() > 0
    if mode == 'depth':
        assert model.fw.depth_query.grad.norm() > 0
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    restored = attach()
    restored.fw.load_state_dict(model.fw.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)
        assert not torch.equal(model.hidden(x), parent.hidden(x))
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw=True, post_fw_adapter=True, post_fw_identity_qo=True, post_fw_aux_weight=.5)


def test_serial_initialization_and_cost():
    model = small_model()
    optimizer_for(model)
    fw = model.fw
    assert fw.o_proj.weight.norm() > 0 and fw.q_proj.weight.norm() > 0
    assert model.blocks[-1].attn.c_proj.weight.count_nonzero() == 0
    assert not hasattr(fw, 'query')
    assert fw.initial(2, torch.float64)[0].shape == (2, 4, 3, 32, 4)
    cost = model_cost(model.config, batch=2)
    assert cost['additional_parameters'] == sum(p.numel() for p in fw.parameters())
    assert cost['components_forward']['inner_mlp_vjp'] == 4*2*6*16*64
    assert cost['components_forward']['fw_q'] == 2*2*8*16*16
    lengths = []
    for block in model.blocks:
        block.attn.c_q.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
    tokens = torch.randint(31, (2, 8))
    model(tokens, tokens.roll(-1, 1)).backward()
    assert lengths == [8, 8, 8]
    assert fw.q_proj.weight.grad.norm() > 0 and fw.controls.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        ConnectionConfig(serial_fw=True, depth_fw=True)


@pytest.mark.parametrize('post,no_qo,inner,mode', [(False, False, 'muon', None), (True, False, 'muon', None),
                                                  (True, True, 'muon', None), (True, False, 'sgd', None),
                                                  (True, False, 'muon', 'online'), (True, False, 'muon', 'static'),
                                                  (True, False, 'muon', 'depth')])
@torch.inference_mode()
def test_serial_causal_boundaries_and_cache(post, no_qo, inner, mode):
    adapter = mode is not None
    model = small_model(post=post, post_fw_no_qo=no_qo, attention_window=3 if post and not no_qo and not adapter else 0,
                        post_fw_adapter=adapter, post_fw_identity_qo=adapter,
                        fw_adapter_mode=mode or 'online',
                        post_fw_inner_optimizer=inner, post_fw_write_scale=1000. if inner == 'sgd' else 1.,
                        residual_projection_init='normal').eval()
    if no_qo or adapter:
        model.fw.controls.weight[-4:].normal_(std=.1)
    x = torch.randint(31, (2, 7))
    x[1, :3] = x[0, :3]
    z = model(x)
    torch.testing.assert_close(z[0], model(x[:1])[0])
    for n in range(1, 7):
        torch.testing.assert_close(z[:, :n], model(x[:, :n]))
    labels = torch.randint(31, x.shape)
    torch.testing.assert_close(model(x, labels), F.cross_entropy(z.flatten(0, 1), labels.flatten()))
    def cache(b):
        return KVCache(b, 2, 8, 8, 3, 'cpu', torch.float64)
    prefix, kv = cache(1), cache(2)
    model(x[:1, :3], kv_cache=prefix)
    kv.prefill(prefix)
    for i, j in ((3, 4), (4, 5), (5, 7)):
        torch.testing.assert_close(z[:, i:j], model(x[:, i:j], kv_cache=kv))
    kv.reset()
    torch.testing.assert_close(z, model(x, kv_cache=kv))


@torch.inference_mode()
def test_post_fw_matches_vanilla_at_initialization():
    model = small_model(post=True).eval()
    torch.manual_seed(42)
    vanilla = build_connection_model(ConnectionConfig(width=16, depth=3, heads=2, vocab_size=31,
                                                      sequence_length=8)).double().eval()
    for name, param in vanilla.named_parameters():
        torch.testing.assert_close(param, model.get_parameter(name), atol=0, rtol=0)
    assert not hasattr(model.fw, 'final_gain')
    ids = torch.randint(31, (2, 8))
    # Zero residual outputs make full and sliding attention identical here.
    torch.testing.assert_close(model.hidden(ids), vanilla.hidden(ids), atol=1e-12, rtol=1e-12)
    # Exercise the saturated region of vanilla's softcap.
    model.lm_head.weight.normal_(std=8.)
    vanilla.lm_head.weight.copy_(model.lm_head.weight)
    raw = vanilla.lm_head(vanilla.hidden(ids))
    assert raw.abs().max() > 30
    torch.testing.assert_close(model(ids), 15 * (raw / 15).tanh(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(model(ids).float(), vanilla(ids), atol=2e-6, rtol=1e-5)


def test_full_post_fw_no_qo_matches_vanilla_and_learns():
    # Nonzero backbone outputs make a change to an attention mask observable.
    opts = dict(width=16, depth=3, heads=2, vocab_size=31, sequence_length=8, streams=1,
                window_pattern='L', attention_window=0, residual_projection_init='normal')
    torch.manual_seed(42)
    model = build_connection_model(ConnectionConfig(**opts, post_fw=True, post_fw_no_qo=True,
                                                    depth_fw_chunk=2)).double().eval()
    torch.manual_seed(42)
    vanilla = build_connection_model(ConnectionConfig(**opts)).double().eval()
    fw = model.fw
    assert fw.q_proj is fw.o_proj is None
    optimizer_for(model)
    cost = model_cost(model.config, batch=2)
    assert cost['additional_parameters'] == sum(p.numel() for p in fw.parameters())
    assert all(cost['components_forward'][key] == 0 for key in ('fw_q', 'fw_o', 'fw_o_vjp'))
    assert all(block.window_size == (-1, 0) for block in model.blocks)
    ids = torch.randint(31, (2, 8))
    labels = ids.roll(-1, 1)
    with torch.no_grad():
        for name, param in vanilla.named_parameters():
            torch.testing.assert_close(param, model.get_parameter(name), atol=0, rtol=0)
        def layers(m):
            return m.backbone(norm(m.wte(ids)), return_layers=True, token_ids=ids)[1]
        torch.testing.assert_close(layers(model), layers(vanilla), atol=0, rtol=0)
        torch.testing.assert_close(model.hidden(ids), vanilla.hidden(ids), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(model(ids).float(), vanilla(ids), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(model(ids, labels).float(), vanilla(ids, labels, dense=True))
    model.train()
    model(ids, labels).backward()
    grad = fw.controls.weight.grad
    assert grad[-4:].norm() > 0 and grad[:-4].count_nonzero() == 0
    with torch.no_grad():
        fw.controls.weight[-4:].normal_(std=.1)
        model.eval()
        online, frozen = model(ids), model(ids, adapt=False)
        torch.testing.assert_close(online[:, :2], frozen[:, :2], atol=0, rtol=0)
        assert not torch.equal(online[:, 2:], frozen[:, 2:])
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw_no_qo=True)
    for invalid in (0., -1., math.nan, math.inf):
        with pytest.raises(ValueError):
            ConnectionConfig(post_fw=True, post_fw_write_scale=invalid)


def test_post_fw_private_projections():
    model = small_model(post=True)
    optimizer, _ = optimizer_for(model)
    fw, attn = model.fw, model.blocks[-1].attn
    for private, original in ((fw.q_proj.weight, attn.c_q.weight),
                              (fw.o_proj.weight, attn.c_proj.weight)):
        assert private.data_ptr() != original.data_ptr()
        torch.testing.assert_close(private, original, atol=0, rtol=0)
        for w in (private, original):
            groups = [g['kind'] for g in optimizer.param_groups for p in g['params'] if p is w]
            assert groups == ['muon']
        before = original.detach().clone()
        with torch.no_grad():
            private.add_(1.)
        assert torch.equal(before, original)


def test_post_fw_runs_full_backbone_once():
    model = small_model(post=True)
    fw = model.fw
    assert fw.hidden == 16
    cost = model_cost(model.config, batch=2)
    assert cost['additional_parameters'] == sum(p.numel() for p in fw.parameters())
    assert cost['components_forward']['inner_mlp_vjp'] == 0
    assert cost['fast_state_elements_per_sequence'] == 4*3*4*16
    lengths = []
    for block in model.blocks:
        block.mlp.c_proj.register_forward_pre_hook(lambda _, a: lengths.append(a[0].size(1)))
    ids = torch.randint(31, (2, 8))
    model(ids, ids.roll(-1, 1)).backward()
    assert lengths == [8, 8, 8]
    attn = model.blocks[-1].attn
    assert attn.c_proj.weight.grad.norm() > 0 and fw.o_proj.weight.grad.norm() > 0
    assert not torch.equal(attn.c_proj.weight.grad, fw.o_proj.weight.grad)
    assert fw.controls.weight.grad.count_nonzero() == 0
    with torch.no_grad():
        attn.c_proj.weight.normal_(std=.1)
        fw.o_proj.weight.normal_(std=.1)
    model.zero_grad(set_to_none=True)
    targets = torch.randint(31, ids.shape)
    targets[:, :-2] = -100
    model(ids, targets).backward()
    g = fw.controls.weight.grad
    assert all(p.norm() > 0 for p in g.split((12, 4, 4)))
    assert attn.c_q.weight.grad.norm() > 0 and fw.q_proj.weight.grad.norm() > 0
    model.eval()
    with torch.no_grad():
        online, frozen = model(ids), model(ids, adapt=False)
        torch.testing.assert_close(online[:, :2], frozen[:, :2])
        assert not torch.equal(online[:, 2:], frozen[:, 2:])
        torch.testing.assert_close(model.readout(model.hidden(ids)), online.float(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(model.readout(model.hidden(ids), targets, dense=True),
                                   model(ids, targets).float(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('reduction', ['mean', 'sum', 'none'])
@pytest.mark.parametrize('window,identity_qo,inner,coeffs', [
    (0, False, 'muon', (None, .5)), (2, True, 'muon', (.5, .5)),
    (2, True, 'sgd', (.5, .5)), (2, True, 'muon', (1., 1.))])
def test_auxiliary_backbone_loss_shares_single_pass_and_keeps_online_writes(reduction, window, identity_qo, inner, coeffs):
    online_weight, weight = coeffs
    model = small_model(post=True, post_fw_no_qo=not identity_qo, post_fw_identity_qo=identity_qo,
                        post_fw_inner_optimizer=inner, post_fw_write_scale=1000. if inner == 'sgd' else 1.,
                        post_fw_online_weight=online_weight, post_fw_aux_weight=weight, attention_window=window,
                        window_pattern='S' if window else 'L', residual_projection_init='normal')
    with torch.no_grad():
        model.fw.controls.weight[-4:].normal_(std=.2)
    ids = torch.randint(31, (2, 8))
    labels = ids.roll(-1, 1)
    labels[:, :6] = -100
    calls = []
    handle = model.blocks[0].mlp.c_proj.register_forward_pre_hook(lambda _, a: calls.append(a[0].size(1)))
    actual = model(ids, labels, dense=True, loss_reduction=reduction)
    handle.remove()
    assert calls == [8]
    components = model_cost(model.config, batch=2)['components_forward']
    assert components['aux_vocab_head'] == components['vocab_head']
    assert (components['fw_muon'] == 0) == (inner == 'sgd')
    hidden = norm(model.backbone(norm(model.wte(ids)), token_ids=ids))
    base = model.readout(hidden, labels, dense=True, loss_reduction=reduction)
    # The oracle differentiates the original online NTP updates, independently
    # of the extra supervision on the completed backbone.
    online = reference(model, ids, labels)
    if reduction != 'none':
        online = online.sum() / ((labels != -100).sum() if reduction == 'mean' else 1)
    expected = (.5 if online_weight is None else online_weight)*online + weight*base
    torch.testing.assert_close(actual, expected)
    if reduction == 'mean':
        torch.testing.assert_close(model.training_ce, (online.detach(), base.detach()))
    params = list(model.parameters())
    grads = torch.autograd.grad(actual.sum(), params)
    oracle = torch.autograd.grad(expected.sum(), params)
    for g, ref in zip(grads, oracle):
        torch.testing.assert_close(g, ref, atol=1e-8, rtol=1e-7)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(ids, labels, dense=True, loss_reduction=reduction), online)


def test_outer_fw_loss_coefficients_and_legacy_checkpoints():
    old = ConnectionConfig.from_checkpoint(dict(post_fw=True, post_fw_aux_weight=.5))
    assert old.post_fw_online_weight == old.post_fw_aux_weight == .5
    summed = ConnectionConfig.from_checkpoint(dict(post_fw=True, post_fw_aux_weight=1., post_fw_online_weight=1.))
    assert summed.post_fw_online_weight == summed.post_fw_aux_weight == 1.
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw_aux_weight=.5)
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw=True, post_fw_aux_weight=1.)
    for invalid in (0., -1., math.inf, math.nan):
        with pytest.raises(ValueError):
            ConnectionConfig(post_fw=True, post_fw_aux_weight=1., post_fw_online_weight=invalid)


def test_sgd_skips_orthogonalization_and_keeps_momentum(monkeypatch):
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw_inner_optimizer='sgd')
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw=True, post_fw_inner_optimizer='unknown')
    assert ConnectionConfig.from_checkpoint(dict(post_fw=True)).post_fw_inner_optimizer == 'muon'
    monkeypatch.setattr('nanochat.depth_fw._muon', lambda *_: pytest.fail('SGD called Muon'))
    model = small_model(post=True, post_fw_identity_qo=True, post_fw_inner_optimizer='sgd',
                        post_fw_write_scale=1000., residual_projection_init='normal')
    with torch.no_grad():
        model.fw.controls.weight[-4:].normal_(std=.1)
    ids = torch.randint(31, (2, 8))
    labels = ids.roll(-1, 1)
    labels[:, :-2] = -100
    model(ids, labels).backward()
    # Later chunks must train both the rate and the momentum controls.
    for g in model.fw.controls.weight.grad.split((12, 4, 4)):
        assert 0 < g.norm().item() < math.inf


@pytest.mark.parametrize('aux', [0., .5])
def test_identity_qo_is_a_matched_trainable_control(aux):
    shared = dict(post=True, attention_window=0, post_fw_aux_weight=aux,
                  residual_projection_init='normal')
    plain = small_model(**shared, post_fw_no_qo=True)
    projected = small_model(**shared, post_fw_identity_qo=True)
    optimizer_for(projected)
    a, b = plain.fw, projected.fw
    for name, p in plain.named_parameters():
        torch.testing.assert_close(p, projected.get_parameter(name), atol=0, rtol=0)
    for layer in (b.q_proj, b.o_proj):
        torch.testing.assert_close(layer.weight, torch.eye(16, dtype=torch.float64), atol=0, rtol=0)
    ids = torch.randint(31, (2, 8))
    labels = ids.roll(-1, 1)
    torch.testing.assert_close(plain(ids), projected(ids), atol=0, rtol=0)
    # Exercise nonzero reads and several online writes with the same gates.
    with torch.no_grad():
        a.controls.weight[-4:].normal_(std=.1)
        b.controls.weight.copy_(a.controls.weight)
    first = plain(ids, labels, dense=True)
    second = projected(ids, labels, dense=True)
    torch.testing.assert_close(first, second, atol=1e-12, rtol=1e-12)
    first.backward()
    second.backward()
    for name, p in plain.named_parameters():
        torch.testing.assert_close(p.grad, projected.get_parameter(name).grad, atol=1e-9, rtol=1e-8)
    assert b.q_proj.weight.grad.norm() > 0 and b.o_proj.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        ConnectionConfig(post_fw=True, post_fw_identity_qo=True, post_fw_no_qo=True)
