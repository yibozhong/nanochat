from dataclasses import replace

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.depth_remainders import encode, read
from nanochat.engine import KVCache
from nanochat.packed_training import seed_all
from test_momentum import gpu, inputs, make


def test_two_lift_expectation_and_derivatives(gpu):
    query, source = [torch.randn(2, 5, 16, device='cuda', dtype=torch.float64,
                                 requires_grad=True) for _ in range(2)]
    message = encode(source)
    actual = read(query, message)
    # Enumerate nearby raw source lifts independently of the wrapped polynomial.
    neighbors = source.unsqueeze(-1) + 2 * torch.arange(-16, 17, device='cuda')
    idx = (neighbors - query.unsqueeze(-1)).abs().topk(2, largest=False).indices
    nearest, second = neighbors.gather(-1, idx).unbind(-1)
    weight = .5 * (query - nearest).abs().pow(3)
    reference = (1-weight)*nearest + weight*second
    torch.testing.assert_close(actual, reference)
    weights = torch.randn_like(query)
    def vjp(result):
        return torch.autograd.grad((result * weights).sum(), (query, source), retain_graph=True)
    for got, want in zip(vjp(actual), vjp(reference)):
        torch.testing.assert_close(got, want)
    torch.testing.assert_close(read(query, encode(source+6)), actual)
    torch.testing.assert_close(read(query-4, message), actual-4)
    torch.testing.assert_close(read(query, message, 'cut'), query)
    shifted = query.roll(1, dims=-1)
    torch.testing.assert_close(read(query, message, 'shift_reader')-query, read(shifted, message)-shifted)
    torch.testing.assert_close(read(query, source, 'literal'), source)
    tie = torch.ones(1, dtype=torch.float64, device='cuda', requires_grad=True)
    zero = torch.zeros_like(tie)
    assert torch.autograd.grad(read(tie, zero).sum(), tie)[0].item() == 3
    for sign in (-1, 1):
        epsilon = sign * 1e-6
        torch.testing.assert_close((read(tie + epsilon, zero)-read(tie, zero))/epsilon,
                                   3*torch.ones_like(tie), rtol=2e-6, atol=1e-6)


def test_initialization_interventions_and_causal_inference(gpu):
    config = ConnectionConfig(depth=4, width=128, heads=2, sequence_length=32,
                              vocab_size=256, streams=1, residual_projection_init='zero')
    with pytest.raises(ValueError):
        replace(config, depth_remainders=True, vanilla_value_embeddings=True)
    baseline = make(config, perturb=False)
    seed_all(42)
    model = make(replace(config, depth_remainders=True), perturb=False)
    assert baseline.state_dict().keys() == model.state_dict().keys()
    for name, param in baseline.named_parameters():
        assert torch.equal(model.get_parameter(name), param)
    ids, labels = inputs()
    with torch.no_grad():
        assert torch.equal(model(ids), baseline(ids))
        for block in model.blocks:
            block.attn.c_proj.weight.normal_(std=.02)
            block.mlp.c_proj.weight.normal_(std=.02)
        baseline.load_state_dict(model.state_dict())
        full = model(ids)
        alt = ids.clone()
        alt[:,8:] = (alt[:,8:]+17) % config.vocab_size
        assert torch.equal(full[:,:8], model(alt)[:,:8])
        cache = KVCache(2, 2, 32, 64, 4, 'cuda', torch.bfloat16)
        pieces = [model(ids[:,i:j].contiguous(), kv_cache=cache) for i,j in ((0,3),(3,5),(5,16))]
        assert cache.get_pos() == 16 and (torch.cat(pieces,dim=1)-full).norm() < .025*full.norm()
        for mode in ('cut', 'shift_reader', 'literal'):
            for block in model.blocks:
                block.remainder_mode = mode
            intervened = model(ids)
            assert not torch.equal(intervened, full)
            if mode == 'cut':
                assert torch.equal(intervened, baseline(ids))
        for block in model.blocks:
            block.remainder_mode = 'decode'
    loss = model(ids, labels)
    assert loss.isfinite()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None and param.grad.isfinite().all()
