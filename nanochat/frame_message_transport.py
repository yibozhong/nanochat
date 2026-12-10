"""Rotate already-live four-read messages by a fraction of the actual frame rotation."""
import torch
from nanochat.frame_write_expiry import normalized_read, write
from nanochat.writer_expiry import gate_values


def transport(messages, h, t, update, control, expiry, fraction):
    if fraction == 0.:
        return messages
    short, conditional, _ = gate_values(update, expiry)
    u = update.float()
    perm = ((1-short)*(1-conditional)*u.unflatten(-1,(expiry.size(0),-1))).flatten(-2)
    phi = control[1]
    p = phi.cos()*h.float() + phi.sin()*t.float()
    z = perm * (control[2].sigmoid()*torch.rsqrt(.0025+u.square().mean(-1,keepdim=True)))
    def dot(a,b):
        return (a*b).mean(-1,keepdim=True)
    pp, pz, zz = dot(p,p), dot(p,z), dot(z,z)
    det = (pp*zz-pz.square()).clamp_min(0.)
    # The full Cayley angle is 2 atan(sqrt(det)). The limit at zero is fraction.
    norm = det.clamp_min(1e-12).sqrt()
    scale = (fraction*norm.atan()).tan()/norm
    one = 2*scale/(1+scale.square()*det)
    two = one*scale
    def rotate(message):
        x = message.float()
        px, zx = dot(p,x),dot(z,x)
        return (x + (one*px+two*(pz*px-pp*zx))*z
                  + (-one*zx+two*(pz*zx-zz*px))*p).to(message.dtype)
    return tuple(rotate(m) for m in messages)


def step(state, update, control, expiry, fraction, fused=False):
    # due-now expires after this read. The fresh short and four-read writes are born after this rotation.
    moving = transport(state[3:6], *state[:2], update, control, expiry, fraction)
    return write((*state[:3],*moving), update, control, expiry, fused=fused)


def block_forward(block,state,cos,sin,kv_cache,frame,expiry,gains):
    fused = block.fuse_frame_expiry
    q = normalized_read(state,frame[0],gains[0],fused=fused)
    u = block.attn(q,None,(cos,sin),(-1,0),kv_cache)
    state = step(state,u,frame[0],expiry[0],block.message_rotation,fused)
    q = normalized_read(state,frame[1],gains[1],fused=fused)
    return step(state,block.mlp(q),frame[1],expiry[1],block.message_rotation,fused)
