"""The negative MuonAdamW update VJP for single-GPU packed lookahead NTP."""
from unittest.mock import patch

import torch
from torch.func import functional_call
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat import optim


def adam_next_and_reference(p, g, future, first, second, lr, wd, b1, b2, eps, step):
    """Return the rounded next weight and negative update VJP before final storage rounding."""
    g = g.float()
    m = torch.lerp(first.float(), g, 1-b1)
    v = torch.lerp(second.float(), g.square(), 1-b2)
    correction = 1-b2**step
    rms = (v/correction).sqrt()
    denom = rms+eps
    rate = lr/(1-b1**step)
    new_p = (p.float()*(1-lr*wd) - rate*(m/denom)).to(p.dtype)
    # At unused coordinates m=v=g=0, g/denom has a finite derivative.
    drms = torch.where(rms > 0, ((1-b2)/correction)*g/torch.where(rms>0, rms, 1.), 0.)
    sensitivity = rate * ((1-b1) - (m/denom)*drms) / denom
    return new_p, future.float()*sensitivity


def muon_next(g, p, first, second, momentum, beta2, lr, wd, ns_steps, red_dim):
    # Reuse the optimizer's Nesterov, row equilibration, Polar Express and
    # variance normalization. Only private copies of the moments may be written.
    direction = optim.muon_direction(g.clone(), first.clone(), second.clone(),
                                     momentum, beta2, ns_steps, red_dim, p.dtype)
    return p - (lr*direction + lr*wd*p*((direction*p) >= 0))


compiled_adam = torch.compile(adam_next_and_reference, dynamic=False, fullgraph=True)
compiled_muon = torch.compile(muon_next, dynamic=False, fullgraph=True)


def optimizer_reference(model, opt, clean, future, ids, audit=False, diagnostic=False):
    """Compute -J_update(g_current)^T g_future with weights, moments and schedule fixed."""
    names = {id(p): name for name, p in model.named_parameters()}
    ref, predicted, checks = {}, {}, []
    for group in opt.param_groups:
        ps = group['params']
        keys = [names[id(p)] for p in ps]
        state = opt.state.get(ps[0], {})
        lr, wd = group['lr'], group['weight_decay']
        if group['kind'] == 'adamw':
            b1, b2 = group['betas']
            for p, name in zip(ps, keys, strict=True):
                st = opt.state.get(p, {})
                first = st.get('exp_avg')
                second = st.get('exp_avg_sq')
                if first is None:
                    first = second = torch.zeros_like(p)
                # Scheduled rates and the bias-correction step change at every update.
                # Passing scalar tensors avoids specializing the graph for each value.
                scalars = tuple(torch.tensor(v, dtype=torch.float32)
                                for v in (lr, wd, b1, b2, group['eps'], st.get('step', 0) + 1))
                fixed = (first, second, *scalars)
                updated, ref[name] = compiled_adam(p.detach(), clean[name], future[name], *fixed)
                if audit:
                    predicted[name] = updated
        else:
            assert group['kind'] == 'muon'
            p = torch.stack([p.detach() for p in ps])
            g = torch.stack([clean[n] for n in keys]).requires_grad_()
            f = torch.stack([future[n] for n in keys])
            def scalar(value):
                return torch.tensor(value, dtype=torch.float32)
            effective_lr = lr*max(1.,p.size(-2)/p.size(-1))**.5
            red_dim = -1 if p.size(-2) >= p.size(-1) else -2
            first = state.get('momentum_buffer')
            second = state.get('second_momentum_buffer')
            if first is None:
                first = torch.zeros_like(p)
                shape = list(p.shape)
                shape[red_dim] = 1
                second = p.new_zeros(shape)
            fixed = (first, second, scalar(group['momentum']), scalar(group['beta2']),
                     scalar(effective_lr), scalar(wd), group['ns_steps'], red_dim)
            updated = compiled_muon(g, p, *fixed)
            descent = -torch.autograd.grad(updated, g, grad_outputs=f)[0].detach()
            # Fresh zero output projections can make entire upstream matrices'
            # gradients exactly zero. At this initialization the corresponding
            # future cotangent also vanishes. Its VJP is exactly zero, even when
            # autograd encounters a sqrt(0) in the Muon normalization.
            descent = torch.where(f.ne(0).any(dim=(-2, -1), keepdim=True), descent, 0.)
            ref.update(zip(keys, descent.unbind(), strict=True))
            if audit:
                predicted.update(zip(keys, updated.detach().unbind(), strict=True))
                # Directional secant of the actual-precision functional forward.
                # The sign mask and BF16 rounding make its small-scale slope piecewise.
                with torch.no_grad():
                    unit = descent/descent.norm()
                    h = .01*g.norm()
                    fd = (((compiled_muon(g+h*unit,p,*fixed) - compiled_muon(g-h*unit,p,*fixed))*f).sum()/(2*h))
                    checks.append(dict(shape=list(p.shape),secant_to_vjp=float(fd/(-descent.norm()))))
    # An absent current input row has identically zero mixed derivative. Drop
    # those rows before normalizing the adjoint for the mixed HVP.
    emb = ref['wte.weight']
    active = torch.zeros(emb.shape[0], device=emb.device, dtype=torch.bool)
    active[ids.flatten()] = True
    masked = emb * active[:, None]
    stats = {}
    if diagnostic:
        total = sum(value.float().square().sum() for value in ref.values())
        dropped = (emb.square().sum() - masked.square().sum()) / total
        stats = dict(inactive_embedding_squared_fraction=dropped.item(), muon_secants=checks)
    ref['wte.weight'] = masked
    return ref, predicted, stats


def exact_probes(model, reference):
    """Freeze the native BF16 forward weights and normalize the optimizer cotangent."""
    norms = torch._foreach_norm(list(reference.values()), 2, dtype=torch.float32)
    length = torch.linalg.vector_norm(torch.stack(norms))
    if not torch.isfinite(length):
        raise FloatingPointError('Nonfinite optimizer-aware reference')
    inverse = torch.where(length > 0, length.reciprocal(), 0.)
    directions = {name: value.float() * inverse for name, value in reference.items()}
    weights = {name: param.detach().to(model.wte.weight.dtype).float().requires_grad_()
               for name, param in model.named_parameters() if name != 'wte.weight'}
    return weights, directions


def exact_perturbation(model, ids, targets, embeddings, probes, strength, *, chunk=4, tf32=True):
    """Compute the mixed HVP directly, retaining only a few sequences' double-backward graph."""
    weights, directions = probes
    result = []
    prior_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        # The native FA2 and fused CE backward kernels do not support double backward.
        # Math SDPA and dense softcapped CE evaluate the same vanilla NTP objective.
        with sdpa_kernel(SDPBackend.MATH), patch.object(model, 'compiled_steps', None):
            for start in range(0, len(ids), chunk):
                sl = slice(start, start + chunk)
                emb = embeddings[sl].detach().float().requires_grad_()
                loss = functional_call(model, weights, (ids[sl], targets[sl]),
                                       dict(input_embeddings=emb, dense=True))
                first = torch.autograd.grad(loss, (emb, *weights.values()), create_graph=True)
                # Contract the embedding table contribution on gathered rows. This is
                # identical to scattering the first gradient through the embedding lookup.
                inputs = (F.embedding(ids[sl], directions['wte.weight']), *(directions[n] for n in weights))
                mixed = torch.autograd.grad(first, emb, grad_outputs=inputs)[0].detach()
                with torch.no_grad():
                    norm = mixed.norm(dim=(-2, -1), keepdim=True)
                    radius = strength * emb.norm(dim=(-2, -1), keepdim=True)
                    result.append(mixed * (radius / torch.where(norm > 0, norm, 1.)))
                del first, loss
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior_tf32
    return torch.cat(result)
