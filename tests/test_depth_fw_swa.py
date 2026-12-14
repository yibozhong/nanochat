"""Local attention including the final layer and the independent depth memory."""
from dataclasses import asdict

import pytest
import torch

from nanochat import flash_attention
from nanochat.connection_cost import model_cost
from nanochat.connection_model import ConnectionConfig, build_connection_model
from nanochat.engine import KVCache
from nanochat.gpt import norm


def model_with_window(fw, *, init='normal', window=3):
    torch.manual_seed(42)
    cfg = ConnectionConfig(width=16, heads=2, depth=3, sequence_length=12, vocab_size=31,
                           streams=1, window_pattern='S', attention_window=window,
                           depth_fw_qo=fw, depth_fw_hidden=24, depth_fw_chunk=2,
                           residual_projection_init=init)
    return build_connection_model(cfg).double()


def test_matched_initialization_and_cost():
    local = model_with_window(False, init='zero')
    full = model_with_window(False, init='zero', window=0)
    memory = model_with_window(True, init='zero')
    for name, value in local.state_dict().items():
        for other in (full, memory):
            torch.testing.assert_close(other.state_dict()[name], value, atol=0, rtol=0)
    assert memory.fw.o_proj.weight.count_nonzero() == 0
    assert ConnectionConfig.from_checkpoint(asdict(memory.config)).attention_window == 3
    ids = torch.randint(31, (2, 12))
    torch.testing.assert_close(memory(ids), local(ids).double(), rtol=1e-6, atol=1e-7)
    for model in (local, memory):
        parts = model_cost(model.config, batch=2)['components_forward']
        assert parts['attention'] == 4*2*16*3*sum(min(t+1, 3) for t in range(12))
    with pytest.raises(ValueError):
        model_with_window(False, window=-1)


@pytest.mark.parametrize('fw', [True, False])
def test_every_layer_is_local(fw, monkeypatch):
    model = model_with_window(fw)
    calls = []
    original = flash_attention.flash_attn.flash_attn_func

    def check(q, k, v, causal, window_size):
        calls.append((q.size(1), window_size))
        assert causal
        return original(q, k, v, causal=causal, window_size=window_size)

    monkeypatch.setattr(flash_attention.flash_attn, 'flash_attn_func', check)
    tokens = torch.randint(31, (2, 12))
    model(tokens, tokens.roll(-1, 1), dense=True).backward()
    assert calls == [(12, (2, 0))] * 3
    if fw:
        assert model.fw.controls.weight.grad.norm() > 0
    # Across three local layers the final position has a seven-token receptive field.
    x = model.wte(tokens)
    h = model.backbone(norm(x))
    grad, = torch.autograd.grad(h[:, -1].sum(), x)
    assert grad[:, :5].count_nonzero() == 0
    assert grad[:, 5].norm() > 0


@torch.inference_mode()
@pytest.mark.parametrize('fw', [True, False])
def test_causal_cache_across_windows(fw):
    model = model_with_window(fw).eval()
    x = torch.randint(31, (2, 11))
    reference = model(x)
    cache = KVCache(2, 2, 12, 8, 3, 'cpu', torch.float64)
    for start, end in ((0, 4), (4, 5), (5, 9), (9, 11)):
        torch.testing.assert_close(model(x[:, start:end], kv_cache=cache), reference[:, start:end])
    torch.testing.assert_close(model(x[:, :7]), reference[:, :7])


def test_row_pairing_keeps_inputs_and_observed_ntp(tmp_path):
    import json
    import numpy as np
    from nanochat.packed_training import PackedData
    rows = np.array([[7, 1, 2, 3, 4], [7, 5, 6, 8, 9],
                     [7, 10, 11, 12, 13], [7, 14, 15, 16, 17]], dtype=np.uint16)
    rows.tofile(tmp_path/'train.bin')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(sequence_length=4, files={'train': {'rows':4}})))
    source = PackedData(tmp_path)
    paired = PackedData(tmp_path, pair_rows=True)
    assert paired.context_length == 8 and len(paired.arrays['train']) == 2
    x, y = paired.batch('train', 0, 2, device='cpu')
    original, targets = source.batch('train', 0, 4, device='cpu')
    torch.testing.assert_close(x, original.view(2, 8))
    torch.testing.assert_close(y[:, :-1], x[:, 1:])
    torch.testing.assert_close(y[:, -1], targets[1::2, -1])
    assert (y[:, 3] == paired.bos_token_id).all()
    torch.testing.assert_close(paired.batch('train', 1, 1, device='cpu')[0], x[1:])


def test_frozen_fw_only_disables_writes():
    model = model_with_window(True)
    x = torch.randint(31, (2, 10))
    with pytest.raises(ValueError, match='stateless evaluation'):
        model(x, adapt=False)
    model.eval()
    with torch.no_grad():
        online = model(x)
        frozen = model(x, adapt=False)
        torch.testing.assert_close(online[:, :2], frozen[:, :2])
        assert not torch.equal(online[:, 2:], frozen[:, 2:])
        model.config.depth_fw_chunk = 12
        torch.testing.assert_close(frozen, model(x))
