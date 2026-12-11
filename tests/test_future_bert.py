from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

from nanochat.future_bert import FutureBert
from nanochat.future_bert_data import batch, grouped_ce, shuffled_prefix_rows
from nanochat.future_bert_protocol import CORPUS_PER_STEP, TARGETS_PER_STEP, HISTORY, HORIZON, WINDOW, FutureBertConfig, counts
from nanochat.packed_training import PackedData, atomic_save, seed_all, snapshot, json_write
from scripts.future_bert_train import optimizer_for, restore, save_encoder, train_step


def test_hand_aligned_masks_labels_and_prefix_permutation():
    # Example x[i]=i. The last history token is 255, so masks must score 256..383.
    rows = np.arange(3*2049, dtype=np.int64).reshape(3, 2049)
    data = SimpleNamespace(arrays={'dev':rows})
    h,y=batch(data,'dev',0,2,'cuda')
    encoder=FutureBert()
    ids=encoder.masked_input_ids(h).cpu()
    assert ids[0].tolist() == list(range(256)) + [32768]*128
    assert y[0].tolist()==list(range(256,384))
    assert y[1,0].item()==640 and h[5,0].item()==2049
    assert h.shape==(10,256) and y.shape==(10,128)
    rows[0,256:384] = 999
    new_h,new_y=batch(data,'dev',0,2,'cuda')
    assert torch.equal(new_h,h) and torch.equal(encoder.masked_input_ids(new_h).cpu(),ids)
    assert (new_y[0]==999).all() and torch.equal(new_y[1:],y[1:])
    perm=shuffled_prefix_rows(3,42)
    paired_h,paired_y=batch(data,'dev',0,2,'cuda',perm)
    assert sorted(perm.tolist())==list(range(3)) and (perm!=np.arange(3)).all()
    assert torch.equal(new_y,paired_y) and not torch.equal(paired_h,h)
    assert paired_h[0].tolist()==list(rows[perm[0],:256])
    sums=torch.arange(1,129,dtype=torch.float64)*3
    assert grouped_ce(sums,3)==dict(ce=64.5,ce_offset_1=1.,ce_offset_2_8=5.,ce_offset_9_32=20.5,
                                    ce_offset_33_64=48.5,ce_offset_65_128=96.5)


def test_real_data_ce_attention_resume_and_frozen_export(tmp_path):
    seed_all(42)
    data=PackedData('../data')
    model=FutureBert().cuda()
    assert model.token_embedding.weight.data_ptr()==model.output_weight.data_ptr()
    assert model.output_weight.shape==(32768,256)
    assert sum(p.numel() for p in model.layers.parameters())+model.norm.weight.numel()==4_721_920
    h,y=batch(data,'train',0,1,'cuda')
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model.prediction_hidden(h)
        assert hidden.shape==(5,128,256) and torch.isfinite(hidden).all()
        a=model.encode(h)
        altered=h.clone();altered[:,-1]=(altered[:,-1]+1)%32768
        assert (a[:,0]-model.encode(altered)[:,0]).abs().max()>0  # later history reaches earlier positions
        assert not torch.equal(hidden[:,0],hidden[:,-1])
        logits=model(h)
        dense=F.cross_entropy(logits.flatten(0,1).float(),y.flatten(),reduction='none').view_as(y)
        fused=model.target_losses(h,y,reduction='none')
        torch.testing.assert_close(fused.float(),dense,rtol=.003,atol=.012)
        torch.testing.assert_close(model.target_losses(h,y).float(),dense.mean(),atol=.012,rtol=.003)
    opt=optimizer_for(model)
    full_h,full_y=batch(data,'train',0,16,'cuda')
    loss,grad,_=train_step(model,opt,full_h,full_y,0)
    assert grad>0 and torch.isfinite(model.token_embedding.weight.grad).all()
    assert model.token_embedding.weight.grad[model.mask_id].abs().sum()>0
    source=dict(run_id='local-smoke',seed=42)
    latest=tmp_path/'latest.pt'
    atomic_save(snapshot(model,opt,1,source=source,data_manifest=data.manifest,model_config=asdict(model.config),
                         counts=counts(1),training_seconds=0.,best_dev_ce=loss),latest)
    h2,y2=batch(data,'train',16,16,'cuda')
    next_loss,_,_=train_step(model,opt,h2,y2,1)
    resumed=FutureBert().cuda()
    opt2=optimizer_for(resumed)
    step,_,_=restore(latest,resumed,opt2,source,data.manifest)
    assert step==1 and counts(step)['next_packed_row']==16
    resumed_loss,_,_=train_step(resumed,opt2,h2,y2,step)
    assert abs(next_loss-resumed_loss)<2e-4
    with torch.no_grad():
        reference=model.prediction_hidden(h)
        torch.testing.assert_close(resumed.prediction_hidden(h),reference,rtol=.005,atol=.006)
    pt=tmp_path/'final.pt'
    save_encoder(pt,model,source,2,{'ce':next_loss})
    archive_path=tmp_path/'checkpoints.tar'
    with tarfile.open(archive_path,'w') as ar:
        ar.add(pt,arcname='checkpoints/final.pt')
    for path in (pt,archive_path):
        frozen=FutureBert.from_checkpoint(path,device='cuda')
        assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
        torch.testing.assert_close(frozen.prediction_hidden(h),reference,atol=0,rtol=0)
    json_write(Path('../results/bert-smoke-evidence.json'),dict(
        hand_example=dict(last_history=255,first_target=256,last_target=383,mask_id=model.mask_id),
        backbone_parameters=4_721_920,hidden_shape=list(hidden.shape),loss_step_1=loss,loss_step_2=next_loss,
        resumed_loss_step_2=resumed_loss,corpus_per_step=CORPUS_PER_STEP,targets_per_step=TARGETS_PER_STEP))
