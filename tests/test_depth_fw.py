"""Independent online-autograd oracle, causality, cache and accelerated CE checks."""
from dataclasses import asdict
import math

import pytest
import torch
import torch.nn.functional as F

from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, build_connection_model, optimizer_for
from nanochat.depth_fw import _NS
from nanochat.engine import KVCache
from nanochat.gpt import norm, apply_rotary_emb


def small_model(**kwargs):
    torch.manual_seed(42)
    c = ConnectionConfig(width=16, depth=3, heads=2, vocab_size=31, sequence_length=8,
                         residual_projection_init='normal', depth_fw=True,
                         depth_fw_hidden=24, depth_fw_chunk=2, **kwargs)
    model = build_connection_model(c).double()
    with torch.no_grad():
        model.lm_head.weight.normal_(std=.2)
    return model


def reference(model, x, y):
    """Each projection has its own unbatched update via create_graph=True."""
    fw = model.fw
    _, layers = model.backbone(norm(model.wte(x)), return_layers=True)
    d = layers.size(-1)
    pre = F.rms_norm(layers, (d,), fw.in_gain, 1e-6)
    rates = F.softplus(fw.controls(pre)[..., :3] + math.log(math.expm1(.001)))
    beta = fw.controls(pre)[..., 3].sigmoid()
    query = pre @ fw.q_proj.weight.T if model.config.depth_fw_qo else pre
    q = F.silu(query * fw.scale + fw.shift)
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-5) * math.sqrt(d / 192)
    q = apply_rotary_emb(q.view(*x.shape, -1, 8), model.cos[:, :x.size(1)],
                         model.sin[:, :x.size(1)]).reshape_as(pre)
    seed = [fw.left[i] @ fw.right[i] + fw.eye for i in (0, 1)]
    rows = []
    for b in range(len(x)):
        master = w = (seed[0], fw.down, seed[1])
        momentum = [0., 0., 0.]
        losses = []
        for i in range(0, x.size(1), 2):
            s = slice(i, i+2)
            z = q[b, s]
            raw = F.linear(F.silu(F.linear(z, w[0])) * F.linear(z, w[2]), w[1])
            values = F.rms_norm(raw, (d,), fw.out_gain, 1e-6)
            scores = F.rms_norm(values, (d,), eps=1e-6) @ fw.query
            # Independently project each value while computing the scores in FW space.
            if model.config.depth_fw_qo:
                values = values @ fw.o_proj.weight.T
            mixed = (scores.softmax(-1).unsqueeze(-1) * values).sum(1)
            logits = 15 * torch.tanh(model.lm_head(norm(layers[b, s, -1] + mixed)) / 15)
            losses.append(F.cross_entropy(logits, y[b, s], reduction='none'))
            if i+2 >= x.size(1):
                break
            inner = F.cross_entropy(logits, x[b, i+1:i+3])
            dy, = torch.autograd.grad(inner, raw, create_graph=True)
            new_w, new_master = [], []
            for j in range(3):
                g, = torch.autograd.grad(raw, w[j], dy * rates[b, s, :, j:j+1], create_graph=True)
                momentum[j] = beta[b, s].mean() * momentum[j] - g
                a = momentum[j] if j == 1 else momentum[j].T
                a = a / (a.norm() + 1e-7)
                for ca, cb, cc in _NS:
                    p = a @ a.T
                    a = ca*a + (cb*p + cc*p@p)@a
                m = master[j] + (a if j == 1 else a.T)
                new_master.append(m)
                new_w.append(m / (m.norm(dim=1, keepdim=True)+1e-5) * w[j].norm(dim=1, keepdim=True))
            master, w = new_master, new_w
        rows.append(torch.cat(losses))
    return torch.stack(rows)


@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('qo', [False, True])
def test_unrolled_meta_gradients(recompute, qo):
    model = small_model(activation_checkpoint=recompute, depth_fw_qo=qo)
    x = torch.randint(31, (2, 5))
    y = torch.randint(31, x.shape)
    y[:, :4] = -100  # Only the future chunk supervises the outer loss.
    actual = model(x, y, loss_reduction='none')
    expected = reference(model, x, y)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    params = list(model.parameters())
    grads = torch.autograd.grad(actual.sum(), params)
    oracle = torch.autograd.grad(expected.sum(), params)
    for (name, _), g, ref in zip(model.named_parameters(), grads, oracle):
        torch.testing.assert_close(g, ref, atol=1e-8, rtol=1e-7, msg=lambda m: name + ' ' + m)
        if name in ('fw.controls.weight', 'fw.q_proj.weight', 'fw.o_proj.weight'):
            assert g.abs().sum() > 0


@pytest.mark.parametrize('qo', [False, True])
def test_single_full_backbone_pass_and_cost(qo):
    model = small_model(depth_fw_qo=qo)
    lengths = []
    for block in model.blocks:
        block.attn.c_q.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
    tokens = torch.randint(31, (2, 8))
    model(tokens, tokens.roll(-1, 1)).backward()
    assert lengths == [8, 8, 8]
    cost = model_cost(model.config, batch=2)
    assert cost['additional_parameters'] == sum(p.numel() for p in model.fw.parameters())
    assert cost['components_forward']['inner_head_vjp'] == 2*2*6*16*31
    assert cost['estimated_forward_flops'] == sum(cost['components_forward'].values())
    if qo:
        assert cost['components_forward']['fw_q'] == 2*2*8*3*16*16
        assert cost['components_forward']['fw_o'] == 2*2*8*16*16
        assert cost['components_forward']['fw_o_vjp'] == 2*2*6*16*16


def test_private_qo_init_and_legacy_checkpoint():
    options = dict(width=16, depth=3, heads=2, vocab_size=31, sequence_length=8,
                   depth_fw_chunk=2, depth_fw_hidden=24)
    torch.manual_seed(42)
    old = build_connection_model(ConnectionConfig(depth_fw=True, **options))
    legacy = asdict(old.config)
    legacy.pop('depth_fw_qo')
    restored = build_connection_model(ConnectionConfig.from_checkpoint(legacy))
    restored.load_state_dict(old.state_dict(), strict=True)
    assert restored.fw.q_proj is None and restored.fw.o_proj is None

    torch.manual_seed(42)
    model = build_connection_model(ConnectionConfig(depth_fw_qo=True, **options))
    for name, value in old.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    optimizer, _ = optimizer_for(model)
    muon = [p for group in optimizer.param_groups if group['kind']=='muon' for p in group['params']]
    fw, attn = model.fw, model.blocks[-1].attn
    for new, source in ((fw.q_proj, attn.c_q), (fw.o_proj, attn.c_proj)):
        assert new.bias is None and new.weight.data_ptr() != source.weight.data_ptr()
        torch.testing.assert_close(new.weight, source.weight, atol=0, rtol=0)
        assert sum(p is new.weight for p in muon) == 1

    # NanoChat initializes attention O to zero. FW O must receive a gradient
    # immediately, then pass gradients to Q and the online state on step two.
    ids = torch.randint(31, (2, 8))
    targets = torch.randint(31, (2, 8))
    model(ids, targets).backward()
    assert fw.o_proj.weight.grad.norm() > 0
    assert fw.q_proj.weight.grad.count_nonzero() == 0
    with torch.no_grad():
        fw.o_proj.weight.add_(fw.o_proj.weight.grad, alpha=-.1)
    model.zero_grad(set_to_none=True)
    model(ids, targets).backward()
    for w in (fw.q_proj.weight, fw.o_proj.weight, fw.down, fw.controls.weight):
        assert torch.isfinite(w.grad).all() and w.grad.norm() > 0


@pytest.mark.parametrize('qo', [False, True])
@torch.inference_mode()
def test_causal_rows_and_cached_boundary(qo):
    model = small_model(depth_fw_qo=qo).eval()
    x = torch.randint(31, (2, 7))
    x[1, :3] = x[0, :3]
    z = model(x)
    torch.testing.assert_close(z[0], model(x[:1])[0])
    for n in range(1, 7):
        torch.testing.assert_close(z[:, :n], model(x[:, :n]))
    labels = torch.randint(31, x.shape)
    labels[0, :2] = -100
    ref = F.cross_entropy(z.flatten(0, 1), labels.flatten())
    torch.testing.assert_close(model(x, labels), ref)
    torch.testing.assert_close(model.readout(model.hidden(x)), z.float(), atol=1e-6, rtol=1e-5)
    def cache(b):
        return KVCache(b, 2, 8, 8, 3, 'cpu', torch.float64)
    prefix, kv = cache(1), cache(2)
    model(x[:1, :3], kv_cache=prefix)
    kv.prefill(prefix)
    for i, j in ((3, 4), (4, 5), (5, 7)):
        torch.testing.assert_close(z[:, i:j], model(x[:, i:j], kv_cache=kv))
    kv.reset()
    torch.testing.assert_close(z, model(x, kv_cache=kv))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('v,adapt', [(117, True), (32768, True), (32768, False)])
def test_triton_inner_second_derivative(v, adapt):
    from nanochat.depth_fw_ce import ntp
    torch.manual_seed(42)
    x = torch.randn(2, 4, v, device='cuda').mul_(8).requires_grad_()
    y = torch.randint(v, (2, 4), device=x.device)
    y[0, 1] = -100
    inner = torch.randint(v, (2, 4), device=x.device) if adapt else None
    loss, g = ntp(x, y, inner)
    z = 15 * (x / 15).tanh()
    ref = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction='none').view_as(y)
    torch.testing.assert_close(loss, ref, atol=5e-6, rtol=2e-6)
    if adapt:
        ce = F.cross_entropy(z.flatten(0, 1), inner.flatten(), reduction='sum') / 4
        dg, = torch.autograd.grad(ce, x, create_graph=True)
        torch.testing.assert_close(g, dg, atol=2e-7, rtol=1e-5)
        u = torch.randn_like(x)
        loss = loss.sum() + (g*u).sum()
        ref = ref.sum() + (dg*u).sum()
    got, = torch.autograd.grad(loss.sum(), x)
    expected, = torch.autograd.grad(ref.sum(), x)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
