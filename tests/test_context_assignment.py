from itertools import permutations

import torch

from nanochat.context_assignment import assignment_nll, context_loss, permutation_table


from test_momentum import gpu, make


def test_allocation_equals_full_vocab_conditioned_on_the_observed_multiset():
    torch.manual_seed(42)
    logits = torch.randn(3, 4, 9, dtype=torch.float64, device='cuda', requires_grad=True)
    targets = torch.tensor([[3, 0, 3, 0], [4, 1, 8, 6], [5, 5, 5, 5]], device='cuda')
    prob = logits.softmax(-1)
    actual = []
    for p, labels in zip(prob, targets.tolist()):
        distinct = sorted(set(permutations(labels)))
        masses = torch.stack([torch.stack([p[i, label] for i, label in enumerate(candidate)]).prod()
                              for candidate in distinct])
        actual.append(-(masses[distinct.index(tuple(labels))]/masses.sum()).log()/4)
    expected = torch.stack(actual).mean()
    scores = logits.gather(-1, targets[:, None, :].expand(-1, 4, -1))
    indices = permutation_table('cuda')
    result = assignment_nll(scores, targets, indices)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result, logits, retain_graph=True)[0],
                               torch.autograd.grad(expected, logits)[0])
    row = torch.randn_like(scores[..., :1])
    column = torch.randn_like(scores[:, :1, :])
    torch.testing.assert_close(assignment_nll(scores+row+column, targets, indices), result)
    torch.testing.assert_close(assignment_nll(scores[2:], targets[2:], indices), result.new_zeros(()))


def test_separate_hidden_and_output_gradients_match_independent_references():
    torch.manual_seed(7)
    h = torch.randn(8, 3, 12, device='cuda', dtype=torch.double, requires_grad=True)
    w = torch.randn(11, 12, device='cuda', dtype=torch.double, requires_grad=True)
    y = torch.randint(0, 11, (8, 3), device='cuda')
    indices = permutation_table('cuda')
    assignment = context_loss(h, y, w, indices)
    def ce(x):
        scores = 15*((x @ w.T)/15).tanh()
        return torch.nn.functional.cross_entropy(scores.flatten(0, 1), y.flatten())
    dh, dw = torch.autograd.grad(ce(h.detach())+assignment, (h,w), retain_graph=True)
    scores = 15*((h @ w.T)/15).tanh()
    parts = []
    for a in (0, 4):
        for t in range(3):
            targets = y[a:a+4,t]
            parts.append(assignment_nll(scores[a:a+4,t][:,targets], targets, indices))
    expected_hidden, = torch.autograd.grad(torch.stack(parts).mean(),h)
    expected_head, = torch.autograd.grad(ce(h), w)
    torch.testing.assert_close(dh, expected_hidden)
    torch.testing.assert_close(dw, expected_head)
    assert torch.autograd.grad(assignment,w,allow_unused=True) == (None,)
    assert dh.norm() > 0 and dw.norm() > 0


def test_bfloat16_aligned_rows_and_ordinary_single_sequence_inference(gpu):
    from nanochat.connection_model import ConnectionConfig
    config = ConnectionConfig(architecture='vanilla', variant='baseline', depth=2, width=64,
                              heads=2, sequence_length=16, vocab_size=256,
                              residual_projection_init='zero', streams=1)
    model = make(config, perturb=True)
    x = torch.randint(0, config.vocab_size, (4, 13), device='cuda')
    y = x.roll(-1, dims=1)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = model.hidden(x)
        assign = context_loss(h, y, model.lm_head.weight, permutation_table('cuda'))
        ce = model.readout(h.detach(), y)
        torch.testing.assert_close(ce, model.readout(h.detach(), y, dense=True), atol=.003, rtol=.003)
        (ce+assign).backward()
        assert torch.isfinite(ce) and torch.isfinite(assign)
        a = model(x[:1])
        b = model(x)
        torch.testing.assert_close(a.float(), b[:1].float(), atol=.012, rtol=.02)
        changed = x.clone()
        changed[:,7:] = (changed[:,7:]+7) % config.vocab_size
        torch.testing.assert_close(b[:,:7], model(changed)[:,:7], atol=.012, rtol=.02)
