import torch
from nanochat.expiry_typed_ffn import project_parts, write_parts
from nanochat.writer_expiry import permanent_read
from expiry_model_checks import model_checks
from test_momentum import gpu


def test_projection_and_gradient_match_independent_neuron_masks(gpu):
    x = torch.randn(2, 5, 16, device='cuda', dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, 16, device='cuda', dtype=torch.float64, requires_grad=True)
    actual = project_parts(x, w)
    indices = torch.arange(16, device='cuda')
    expected = [(x * mask) @ w.T for mask in (indices<4,(indices>=4)&(indices<8),indices>=8)]
    cot = [torch.randn_like(z) for z in expected]
    def gradients(values):
        return torch.autograd.grad(sum((z*g).sum() for z,g in zip(values,cot)),(x,w))
    for got, ref in zip((*actual,*gradients(actual)),(*expected,*gradients(expected))):
        torch.testing.assert_close(got, ref)


def test_cancelling_writes_reappear_at_distinct_deadlines(gpu):
    h = torch.randn(3, 8, device='cuda', dtype=torch.float64)
    z = torch.zeros_like(h)
    one, four = torch.randn_like(h), torch.randn_like(h)
    durable = -one-four
    state = h,z,z,z,z
    merged = write_parts(state,(one,four,durable), merge=True)
    state = write_parts(state,(one,four,durable))
    for age in range(1,7):
        target = h+durable + (one if age==1 else z) + (four if age<=4 else z)
        torch.testing.assert_close(state[0], target, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(permanent_read(state), h+durable, atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(merged[0], h, atol=2e-6,rtol=1e-5)
        state = write_parts(state,(z,z,z))
        merged = write_parts(merged,(z,z,z))


def test_fresh_cache_and_backward(gpu):
    model_checks('expiry_typed_ffn')
