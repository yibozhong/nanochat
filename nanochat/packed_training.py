"""Frozen packed-data utilities for single-GPU connection experiments."""
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from nanochat.procedural_objective import independent_examples


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),
        torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(state,path):
    path=Path(path); tmp=path.with_suffix('.tmp')
    torch.save(state,tmp); tmp.replace(path)


def json_write(path,value):
    path=Path(path); tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(path)


class PackedData:
    def __init__(self,root='data'):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        self.arrays={}
        for split,info in self.manifest['files'].items():
            self.arrays[split]=np.memmap(self.root/(split+'.bin'),mode='r',dtype=np.uint16,
                shape=(info['rows'],self.manifest['sequence_length']+1))

    @property
    def bos_token_id(self):
        # The packed loader starts every row with the tokenizer's document BOS.
        return int(self.arrays['train'][0, 0])

    def batch(self,split,start,n,device='cuda'):
        a=self.arrays[split]
        assert start+n <= len(a), (split,start,n,len(a))
        rows=torch.from_numpy(np.array(a[start:start+n],dtype=np.int64,copy=True)).to(device)
        return rows[:,:-1].contiguous(),rows[:,1:].contiguous()


def future_prediction_mask(ids, bos, horizon):
    """Keep pairs in the same row with no document boundary in (t, t+horizon]."""
    if horizon < 1:
        raise ValueError('Future latent prediction horizon must be positive')
    if horizon == 1:
        return ids[:, 1:] != bos
    document = (ids == bos).cumsum(dim=1, dtype=torch.int32)
    return document[:, horizon:] == document[:, :-horizon]


@torch.no_grad()
def evaluate(model,data,split='dev',microbatch=16,max_rows=None,prediction_metrics=None,offset_metrics=None,**forward_options):
    was_training=model.training
    model.eval()
    total=0.; count=0
    if prediction_metrics is not None:
        mse_sum = torch.zeros((), device='cuda')
        pair_count = torch.zeros((), device='cuda', dtype=torch.long)
    if offset_metrics is not None:
        from nanochat.two_tower import SLOTS, future_labels
        sums = torch.zeros(SLOTS, device='cuda', dtype=torch.float64)
        counts = torch.zeros(SLOTS, device='cuda', dtype=torch.long)
    limit=len(data.arrays[split]) if max_rows is None else min(max_rows,len(data.arrays[split]))
    for start in range(0,limit,microbatch):
        x,y=data.batch(split,start,min(microbatch,limit-start))
        if offset_metrics is not None:
            labels = future_labels(x, y, data.bos_token_id)
            loss, auxiliary = model.losses(x, y, labels)
            sums += auxiliary.sum(dim=(0,1), dtype=torch.float64)
            counts += (labels >= 0).sum(dim=(0,1))
        elif prediction_metrics is None:
            loss=model(x,y,**forward_options)
        else:
            valid = future_prediction_mask(x, data.bos_token_id, model.config.future_latent_horizon)
            loss, aux = model.future_latent_losses(x, y, valid)
            mse_sum += aux
            pair_count += valid.sum()
        total += loss.item()*y.numel(); count+=y.numel()
    model.train(was_training)
    if prediction_metrics is not None:
        prediction_metrics['prediction_mse'] = (mse_sum / pair_count.clamp_min(1)).item()
    if offset_metrics is not None:
        offset_metrics.update(ce=(sums/counts.clamp_min(1)).tolist(), count=counts.tolist())
    return total/count,count


@torch.no_grad()
def evaluate_procedural(model, batch, microbatch, *, with_accuracy=False, class_ids=None):
    """Score masked next-token predictions with gold prefixes. Optionally return top-1 accuracy."""
    was_training = model.training
    model.eval()
    inputs, targets, masks = batch
    count = int(masks.sum())
    total = torch.zeros((), device='cuda', dtype=torch.float64)
    correct = torch.zeros((), device='cuda', dtype=torch.long)
    try:
        for start in range(0, len(inputs), microbatch):
            sl = slice(start, start + microbatch)
            x, y, mask = (torch.from_numpy(a[sl]).cuda() for a in (inputs, targets, masks))
            with independent_examples(model, x) if class_ids is not None else nullcontext():
                hidden = model.hidden(x)[mask]
            labels = y[mask]
            if class_ids is not None:
                labels = torch.searchsorted(class_ids, labels)
            # Bound the full-vocabulary logits allocation even for packed 2K batches.
            for h, labels_chunk in zip(hidden.split(256), labels.split(256)):
                logits = model.readout(h, class_ids=class_ids)
                losses = torch.nn.functional.cross_entropy(logits, labels_chunk, reduction='none')
                total += losses.sum(dtype=torch.float64)
                if with_accuracy:
                    correct += (logits.argmax(-1) == labels_chunk).sum()
        ce = total.item() / count
        if not math.isfinite(ce):
            raise FloatingPointError('Nonfinite held-out procedural CE')
        return (ce, count, correct.item() / count) if with_accuracy else (ce, count)
    finally:
        model.train(was_training)


def train_step(model,opt,data,step,microbatch=16,batch_tokens=32768,seed=42,masked_batch=None,
               class_ids=None, gradient_stats=None, residual_grads=None, historical=None, lookahead=None, prediction_weight=None, prediction_metrics=None):
    T=model.config.sequence_length
    rows=batch_tokens//T
    assert rows % microbatch == 0
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device='cuda')
    options = dict(passes=model.training_passes(seed, step)) if model.config.latent_feedback else {}
    current = None
    alignment = lookahead if lookahead is not None else historical
    if lookahead is not None:
        if historical is not None or masked_batch is not None:
            raise ValueError('Lookahead requires a single reference and ordinary packed NTP')
        current, probes = lookahead.prepare_step(model, data, step, rows, microbatch)
    else:
        probes = historical.probes(model) if historical is not None else None
    tower_aux = getattr(model.config, 'two_tower_lambda', None) == 1
    if tower_aux:
        from nanochat.two_tower import future_labels
        current = data.batch('train',step*rows,rows)
        labels = future_labels(*current,data.bos_token_id)
        auxiliary_count = (labels >= 0).sum().clamp_min(1)
        ntp_total = torch.zeros_like(total)
    if prediction_weight is not None:
        if alignment is not None or masked_batch is not None:
            raise ValueError('Future latent prediction expects ordinary packed NTP')
        current = data.batch('train', step*rows, rows)
        valid_pairs = future_prediction_mask(current[0], data.bos_token_id, model.config.future_latent_horizon)
        # Normalize once over the entire optimizer batch, including unequal document counts.
        denominator = valid_pairs.sum().clamp_min(1)
        ce_total, aux_total = torch.zeros_like(total), torch.zeros_like(total)
    if masked_batch is not None:
        inputs, targets, mask = (torch.from_numpy(a).to('cuda') for a in masked_batch)
        valid = int(masked_batch[2].sum())
        if valid == 0:
            raise ValueError('Procedural batch contains no supervised outputs')
    with opt.gradient_point() if hasattr(opt, 'gradient_point') else nullcontext():
        for start in range(0,rows,microbatch):
            if masked_batch is None:
                if current is None:
                    x,y=data.batch('train',step*rows+start,microbatch)
                else:
                    x, y = (part[start:start+microbatch] for part in current)
                if probes is not None:
                    embeddings = model.wte(x)
                    delta = alignment.perturbation(model, x, y, embeddings, probes)
                    options['input_embeddings'] = (embeddings + delta).to(embeddings.dtype)
                if tower_aux:
                    ntp, auxiliary = model.losses(x,y,labels[start:start+microbatch])
                    ntp_part = ntp/(rows//microbatch)
                    loss = ntp_part + auxiliary.sum()/auxiliary_count
                    loss.backward()
                    ntp_total += ntp_part.detach()
                    total += loss.detach()
                    continue
                if prediction_weight is not None:
                    valid = valid_pairs[start:start+microbatch]
                    ntp, aux_sum = model.future_latent_losses(x, y, valid)
                    ce_part, aux_part = ntp/(rows//microbatch), aux_sum/denominator
                    ce_total += ce_part.detach()
                    aux_total += aux_part.detach()
                    loss = ce_part + prediction_weight * aux_part
                    loss.backward()
                    total += loss.detach()
                    continue
                if residual_grads is not None and start == 0:
                    depth = model.config.depth
                    def sample(block):
                        def capture(grad):
                            rms = torch.linalg.vector_norm(grad.detach(), dtype=torch.float32) / math.sqrt(grad.numel())
                            residual_grads[f'residual_grad/block_{block+1}_rms'] = rms
                        return capture
                    model.residual_grad_hooks = {i: sample(i) for i in (0, (depth-1)//2, depth-1)}
                    try:
                        output = model(x, y, **options)
                    finally:
                        model.residual_grad_hooks = {}
                else:
                    output = model(x, y, **options)
                loss=output/(rows//microbatch)
                loss.backward()
            else:
                sl = slice(start, start + microbatch)
                if class_ids is None:  # Original whole-head objective for old checkpoints.
                    losses = model(inputs[sl], targets[sl], loss_reduction='none', **options)
                    loss = losses.masked_fill(~mask[sl], 0.).sum() / valid
                    loss.backward()
                else:
                    with independent_examples(model, inputs[sl]):
                        hidden = model.hidden(inputs[sl], **options)
                        logits = model.readout(hidden, class_ids=class_ids)
                        labels = torch.searchsorted(class_ids, targets[sl][mask[sl]])
                        loss = F.cross_entropy(logits[mask[sl]], labels, reduction='sum') / valid
                        loss.backward()
            total += loss.detach()
    if tower_aux and prediction_metrics is not None:
        prediction_metrics.update(ntp_ce=ntp_total.item(), future_ce=(total-ntp_total).item())
    if prediction_weight is not None and prediction_metrics is not None:
        prediction_metrics.update(ntp_ce=ce_total.item(), prediction_mse=aux_total.item())
    # Preserve nanochat's lack of clipping, but stop before a nonfinite update.
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    finite=torch.stack([torch.isfinite(g).all() for g in grads]).all()
    if not bool(finite) or not torch.isfinite(total):
        raise FloatingPointError('Nonfinite loss/gradient before optimizer update')
    if residual_grads is not None:
        expected = {f'residual_grad/block_{i}_rms' for i in (1, (model.config.depth+1)//2, model.config.depth)}
        if residual_grads.keys() != expected:
            raise RuntimeError('Missing residual gradient sample')
        values = torch.stack(list(residual_grads.values())).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError('Nonfinite residual gradient before optimizer update')
        residual_grads.update(zip(residual_grads, values))
    if gradient_stats is not None:
        gradient_stats['gradient_norm'] = torch.stack([g.detach().float().norm() for g in grads]).norm().item()
    if historical is not None:
        historical.capture(model)
    opt.step()
    return total.item()


def snapshot(model,opt,step,**extra):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
        rng=rng_state(),**extra)
