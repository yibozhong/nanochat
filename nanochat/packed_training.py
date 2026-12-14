"""Frozen packed-data utilities for single-GPU connection experiments."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random

import numpy as np
import torch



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
    def __init__(self,root='data', *, pair_rows=False):
        self.root=Path(root)
        self.manifest=json.loads((self.root/'manifest.json').read_text())
        # Keep physical source metadata intact. Pair only adjacent rows within a split.
        self.pair_rows = pair_rows
        self.context_length = self.manifest['sequence_length'] * (2 if pair_rows else 1)
        if pair_rows:
            self.manifest['view'] = 'pair-adjacent-rows-keep-bos-v1'
        self.arrays={}
        for split,info in self.manifest['files'].items():
            self.arrays[split]=np.memmap(self.root/(split+'.bin'),mode='r',dtype=np.uint16,
                shape=(info['rows'],self.manifest['sequence_length']+1))
            if pair_rows:
                if info['rows'] % 2:
                    raise ValueError(f'Cannot pair odd row count in {split}')
                self.arrays[split] = self.arrays[split].reshape(info['rows']//2, 2, -1)

    @property
    def bos_token_id(self):
        # The packed loader starts every row with the tokenizer's document BOS.
        return int(self.arrays['train'].flat[0])

    def batch(self,split,start,n,device='cuda'):
        a=self.arrays[split]
        assert start+n <= len(a), (split,start,n,len(a))
        view = a[start:start+n]
        if self.pair_rows:
            # Retain every input token, including the second BOS. Its predecessor
            # must predict that BOS for the FW inner loss and outer NTP to agree.
            view = np.concatenate((view[:, 0, :-1], view[:, 1]), axis=1)
        rows=torch.from_numpy(np.array(view,dtype=np.int64,copy=True)).to(device)
        return rows[:,:-1].contiguous(),rows[:,1:].contiguous()


@torch.no_grad()
def evaluate(model,data,split='dev',microbatch=16,max_rows=None,**forward_options):
    was_training=model.training
    model.eval()
    total=0.; count=0
    limit=len(data.arrays[split]) if max_rows is None else min(max_rows,len(data.arrays[split]))
    for start in range(0,limit,microbatch):
        x,y=data.batch(split,start,min(microbatch,limit-start))
        loss=model(x,y,**forward_options)
        total += loss.item()*y.numel(); count+=y.numel()
    model.train(was_training)
    return total/count,count


def train_step(model,opt,data,step,microbatch=16,batch_tokens=32768,seed=42,
               gradient_stats=None,residual_grads=None):
    rows=batch_tokens//model.config.sequence_length
    assert rows % microbatch == 0
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device='cuda')
    options = dict(passes=model.training_passes(seed, step)) if model.config.latent_feedback else {}
    with opt.gradient_point() if hasattr(opt, 'gradient_point') else nullcontext():
        for start in range(0,rows,microbatch):
            x,y=data.batch('train',step*rows+start,microbatch)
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
            total += loss.detach()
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
    opt.step()
    return total.item()


def snapshot(model,opt,step,**extra):
    return dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
        rng=rng_state(),**extra)
