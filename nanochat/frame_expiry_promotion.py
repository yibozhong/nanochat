"""Reconsider a four-read message at its last reader with a fixed L1 budget."""
import torch
from nanochat.frame_write_expiry import normalized_read
from nanochat import frame_transport
from nanochat.writer_expiry import gate_values


def promoted(mature, evidence):
    m, z = mature.float(), evidence.float()
    score = 1 + .5*z/(.05+z.abs())
    a = m.abs().mean(-1,keepdim=True)
    b = (m.abs()*score).mean(-1,keepdim=True)
    safe = torch.where(b>0,b,1.)
    ratio = .25*torch.where(b>0,a/safe,1.)
    return ratio*m*score


def step(state, update, control, expiry, timing='late', fused=False):
    h,t,near,due_two,due_three,due_four,mature = state
    if fused and timing=='late' and update.is_cuda and update.dtype==torch.bfloat16:
        from nanochat.frame_expiry_triton import PromotedFrameWrite
        h,t,near,last = PromotedFrameWrite.apply(h,t,update,due_two,control,expiry,mature)
    else:
        credit = promoted(mature, update if timing=='late' else mature)
        s,q,_ = gate_values(update,expiry)
        u = update.float().unflatten(-1,(expiry.size(0),-1))
        long = ((1-s)*(1-q)*u).flatten(-2) + credit
        h,t = frame_transport.write((h,t),long,control,unscaled_power=update.float().square().mean(-1,keepdim=True))
        near = (due_two.float()+(s*u).flatten(-2)).to(update.dtype)
        last = ((1-s)*q*u).flatten(-2).to(update.dtype)
    # The current two-read bucket is at its last read in the next sublayer.
    # This is an alias, distinct from the next short+expiring-medium sum.
    return h,t,near,due_three,due_four,last,due_two


def block_forward(block,state,cos,sin,kv_cache,frame,expiry,gains):
    fused = block.fuse_frame_expiry
    q = normalized_read(state[:6],frame[0],gains[0],fused=fused)
    u = block.attn(q,None,(cos,sin),(-1,0),kv_cache)
    state = step(state,u,frame[0],expiry[0],block.promotion_evidence,fused)
    q = normalized_read(state[:6],frame[1],gains[1],fused=fused)
    return step(state,block.mlp(q),frame[1],expiry[1],block.promotion_evidence,fused)


def timing_control(model, data, batch):
    from nanochat.packed_training import evaluate
    compiled=model.compiled_steps
    settings=[(block.fuse_frame_expiry,block.promotion_evidence) for block in model.blocks]
    model.compiled_steps=None
    try:
        values={}
        for timing in ('early','late'):
            for block in model.blocks:
                block.fuse_frame_expiry=False
                block.promotion_evidence=timing
            values[timing],tokens=evaluate(model,data,microbatch=batch)
            assert tokens==131072
        return dict(tokens=tokens,early_ce=values['early'],late_ce=values['late'],
                    early_minus_late=values['early']-values['late'],l1_fraction=.25)
    finally:
        for block,(fused,timing) in zip(model.blocks,settings):
            block.fuse_frame_expiry=fused
            block.promotion_evidence=timing
        model.compiled_steps=compiled
