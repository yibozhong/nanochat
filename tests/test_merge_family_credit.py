import json
from pathlib import Path

import pytest
import torch

from nanochat.connection_model import ConnectionConfig
from nanochat.merge_family_credit import MergeFamilyCredit
from nanochat.packed_training import train_step
from test_momentum import gpu, make


PARENTS = [(-1,-1)]*4 + [(0,1),(0,2),(1,2),(2,1),(-1,-1),(4,5),(4,6)]


def dense_reference(parents, grad):
    # Explicit pairwise membership, independent of segmented reductions.
    n = len(parents)
    mat = torch.eye(n, device=grad.device, dtype=torch.float64)
    for i, pair in enumerate(parents):
        for role, value in enumerate(pair):
            group = [j for j,p in enumerate(parents) if value >= 0 and p[role] == value]
            if len(group) > 1:
                mat[i, group] += .5/len(group)
    active = mat.diagonal() > 1
    projected = mat @ grad.double()
    norm = projected[active].norm()
    if norm:
        projected[active] *= grad.double()[active].norm()/norm
    return projected.to(grad.dtype), active, mat


def test_group_reference_roles_norm_and_special_tokens(gpu):
    mixer = MergeFamilyCredit(PARENTS,'cuda')
    for dtype in (torch.float32, torch.bfloat16):
        grad = torch.randn(len(PARENTS),37,device='cuda').to(dtype)
        result = mixer.transform(grad)
        expected,active,mat = dense_reference(PARENTS,grad)
        torch.testing.assert_close(result.float(),expected.float(),atol=.012 if dtype==torch.bfloat16 else 1e-6,rtol=.008 if dtype==torch.bfloat16 else 1e-6)
        assert torch.equal(grad[~active], result[~active])
        torch.testing.assert_close(result[active].float().norm(),grad[active].float().norm(),atol=.001,rtol=.001)
        assert torch.linalg.eigvalsh(mat)[0] >= 1-1.e-10
        assert torch.linalg.eigvalsh(mat)[-1] <= 2+1.e-10
    single = torch.zeros(len(PARENTS),3,device='cuda')
    single[4] = 1
    support = mixer.transform(single).norm(dim=1).nonzero().flatten().tolist()
    assert support == [4,5,7]  # shared left or shared right; reversed roles cannot match.
    assert torch.count_nonzero(mixer.transform(torch.zeros_like(single)))==0


def test_actual_tokenizer_and_shape(gpu):
    cfg = Path(__file__).resolve().parents[1]/'research/residual-mechanisms/configs/a2793a7e.json'
    metadata = json.loads(cfg.read_text())['source']['tokenizer']
    credit = MergeFamilyCredit.from_tokenizer(metadata,32768,'cuda')
    assert int(credit.active.sum()) == 32252
    assert [len(plan[1]) for plan in credit.roles] == [3767,2752]
    with pytest.raises(ValueError,match='tokenizer'):
        MergeFamilyCredit.from_tokenizer(dict(metadata,run_id='unrelated'),32768,'cuda')


def test_entire_packed_batch_transforms_only_vocabulary_gradients(gpu):
    cfg = ConnectionConfig(depth=2, width=64, heads=2, sequence_length=16, vocab_size=256,
                           streams=1, residual_projection_init='zero')
    model = make(cfg)
    parents = PARENTS + [(0, 1)]*(256-len(PARENTS))
    credit = MergeFamilyCredit(parents,'cuda')
    opt = torch.optim.SGD(model.parameters(),lr=0.)
    ids = torch.randint(0,256,(4,17),device='cuda')
    class Batch:
        def batch(self,split,start,rows):
            assert split=='train'
            window = ids[start:start+rows]
            return window[:,:-1].contiguous(),window[:,1:].contiguous()
    args = dict(microbatch=2,batch_tokens=64)
    data = Batch()
    vanilla = train_step(model,opt,data,0,**args)
    original = {name:p.grad.clone() for name,p in model.named_parameters() if p.grad is not None}
    measured = train_step(model,opt,data,0,merge_family_credit=credit,**args)
    assert measured == pytest.approx(vanilla,abs=2e-5)
    for name,grad in original.items():
        expected = dense_reference(parents,grad)[0] if name in ('wte.weight','lm_head.weight') else grad
        torch.testing.assert_close(model.get_parameter(name).grad.float(),expected.float(),atol=4e-5,rtol=.015)
    for weight in ('wte.weight','lm_head.weight'):
        assert (model.get_parameter(weight).grad-original[weight]).float().norm() > 0
    with torch.no_grad():
        baseline = model(ids[:,:-1])
        altered = ids[:,:-1].clone()
        altered[:,8:] = (altered[:,8:]+5)%256
        torch.testing.assert_close(baseline[:,:8],model(altered)[:,:8],rtol=.01,atol=.005)
