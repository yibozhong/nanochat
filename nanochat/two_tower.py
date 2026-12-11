"""A persistent causal trunk with one private lookahead group per real token."""
import math
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from nanochat.connection_model import ConnectionBlock, ConnectionModel, _init_ffn_weights
from nanochat.gpt import GPTConfig, norm

SLOTS = 8
WINDOW = 256
PREDICTION_LAYERS = 2
_flex = torch.compile(flex_attention, dynamic=False)


@lru_cache(maxsize=12)
def _block_mask(length, queries, device):
    # Construct only tile metadata. No token-by-token expanded attention mask.
    tile = 128
    qlen, klen = length * queries, length * (1 + SLOTS)
    q0 = torch.arange(0, qlen, tile)[:, None]
    k0 = torch.arange(0, klen, tile)[None, :]
    first = q0 // queries
    last = (q0 + tile - 1).clamp(max=qlen-1) // queries
    k1 = (k0 + tile - 1).clamp(max=klen-1)
    left = (last-WINDOW+1).clamp(min=0) if queries == SLOTS else 0
    earliest = (first-WINDOW+1).clamp(min=0) if queries == SLOTS else 0
    history = (k0 < length) & (k0 <= last) & (k1 >= earliest)
    full = (k1 < length) & (k1 <= first) & (k0 >= left)
    private = (k1 >= length+first*SLOTS) & (k0 < length+(last+1)*SLOTS)

    def tiles(mask):
        # from_kv_blocks expects a complete block-index permutation per row.
        flags = mask.to(torch.int32)
        indices = torch.argsort(flags, dim=-1, descending=True, stable=True)
        return (flags.sum(-1).int()[None,None].to(device),
                indices.int()[None,None].to(device))

    def visible(b, h, q, k):
        t, slot = q // queries, q % queries
        real = (k < length) & (k <= t)
        local = (k >= length) & ((k - length) // SLOTS == t)
        if queries == SLOTS:
            real = real & (k > t - WINDOW)
            local = local & ((k - length) % SLOTS <= slot)
        return real | local

    counts, indices = tiles((history | private) & ~full)
    full_counts, full_indices = tiles(full)
    return BlockMask.from_kv_blocks(counts, indices, full_counts, full_indices,
                                    BLOCK_SIZE=tile, mask_mod=visible,
                                    seq_lengths=(qlen, klen))


def _sparse_read(q, k, v, pk, pv):
    # q and private KV: [B,T,slots,H,D]; real KV: [B,T,H,D].
    b,t,s,h,d = q.shape
    keys = torch.cat((k, pk.flatten(1,2)), dim=1).transpose(1,2)
    values = torch.cat((v, pv.flatten(1,2)), dim=1).transpose(1,2)
    out = _flex(q.flatten(1,2).transpose(1,2), keys, values,
                block_mask=_block_mask(t, s, q.device))
    return out.transpose(1,2).reshape(b,t,s,h*d)


def _cached_read(q, k, v, pk, pv):
    # One real decode step. The same softmax handles the real and private keys.
    b,_,s,h,d = q.shape
    if s == SLOTS:
        k, v = k[:, -WINDOW:], v[:, -WINDOW:]
    keys = torch.cat((k, pk[:,0]), 1)
    values = torch.cat((v, pv[:,0]), 1)
    scores = torch.einsum('bshd,bkhd->bhsk', q[:,0].float(), keys.float()) / math.sqrt(d)
    if s == SLOTS:
        slots = torch.arange(s, device=q.device)
        scores[..., -s:] = scores[..., -s:].masked_fill(slots[:,None] < slots[None,:], -torch.inf)
    out = torch.einsum('bhsk,bkhd->bshd', scores.softmax(-1), values.float())
    return out.to(q.dtype).reshape(b,1,s,h*d)


def future_labels(x, y, bos):
    """[B,T,8], with -1 for a target outside the row or across any BOS."""
    targets = F.pad(y, (0,SLOTS-1), value=-1).unfold(1,SLOTS,1)
    doc = (torch.cat((x[:,:1], y), 1) == bos).cumsum(1, dtype=torch.int32)
    target_docs = F.pad(doc[:,1:], (0,SLOTS-1), value=-1).unfold(1,SLOTS,1)
    return targets.masked_fill(target_docs != doc[:,:-1,None], -1).contiguous()


class TwoTowerModel(ConnectionModel):
    def __init__(self, config):
        super().__init__(config)
        if (config.depth <= PREDICTION_LAYERS or config.two_tower_lambda not in (0,1)
                or config.variant != 'baseline' or config.residual_mode != 'vanilla'
                or config.vanilla_value_embeddings or config.latent_feedback):
            raise ValueError('Two towers require a plain vanilla trunk and lambda 0 or 1')
        self.trunk_layers = config.depth - PREDICTION_LAYERS
        native = GPTConfig(n_embd=config.width,n_head=config.heads,n_kv_head=config.heads,n_layer=config.depth)
        self.lookahead = ConnectionBlock(native, 0, config)
        bound = math.sqrt(3/config.width)
        for proj in (self.lookahead.attn.c_q, self.lookahead.attn.c_k, self.lookahead.attn.c_v):
            nn.init.uniform_(proj.weight, -bound, bound)
        nn.init.zeros_(self.lookahead.attn.c_proj.weight)
        _init_ffn_weights(self.lookahead.mlp.c_fc.weight, self.lookahead.mlp.c_proj.weight, config)
        self.offset_queries = nn.Embedding(SLOTS,config.width)
        nn.init.normal_(self.offset_queries.weight, std=.8)

    def new_cache(self, batch_size):
        from nanochat.engine import KVCache
        c = self.config
        return KVCache(batch_size, c.heads, c.sequence_length, c.width//c.heads,
                       self.trunk_layers+1, self.wte.weight.device, self.wte.weight.dtype)

    def features(self, ids, kv_cache=None):
        b,t = ids.shape
        c = self.config
        start = 0 if kv_cache is None else kv_cache.get_pos()
        if start+t > c.sequence_length or (kv_cache is not None and t != 1):
            raise ValueError('Use a parallel sequence within context or a single cached decode step')
        cos, sin = self.cos[:,start:start+t], self.sin[:,start:start+t]
        x = norm(self.wte(ids))
        for i in range(self.trunk_layers):
            block = self.compiled_steps[i] if self.compiled_steps is not None and kv_cache is None else self.blocks[i]
            x = block(x, cos, sin, kv_cache)

        h, d = c.heads, c.width // c.heads
        def heads(u):
            return u.reshape(*u.shape[:-1], h, d)

        def rotary(u):
            # Anchor t determines RoPE for its real token and ephemeral slots.
            co, si = cos.unsqueeze(2), sin.unsqueeze(2)
            a, b = u.chunk(2, dim=-1)
            return 1.2 * norm(torch.cat((a*co+b*si, b*co-a*si), dim=-1))

        history_proj = self.blocks[self.trunk_layers].attn
        state = norm(x)
        k = rotary(heads(history_proj.c_k(state)).unsqueeze(2)).squeeze(2)
        v = heads(history_proj.c_v(state))
        read = _sparse_read
        if kv_cache is not None:
            kc, vc = kv_cache.get_layer_cache(self.trunk_layers)
            kc[:,start:start+1], vc[:,start:start+1] = k, v
            k, v = kc[:,:start+1], vc[:,:start+1]
            kv_cache.advance(1)
            read = _cached_read

        look = self.lookahead
        seeds = self.offset_queries.weight.to(x.dtype)
        inp = norm(seeds)
        def seed_heads(projection):
            return heads(projection(inp))[None,None].expand(b,t,-1,-1,-1)
        q = rotary(seed_heads(look.attn.c_q))
        pk = rotary(seed_heads(look.attn.c_k))
        pv = seed_heads(look.attn.c_v)
        z = seeds + look.attn.c_proj(read(q, k, v, pk, pv))
        z = norm(z + look.mlp(norm(z)))

        # Both prediction layers share these private projections and the same
        # real bank. Only their Q, output projection, and FFN are layer-local.
        temp_proj = self.blocks[-1].attn
        pk, pv = rotary(heads(temp_proj.c_k(z))), heads(temp_proj.c_v(z))
        for block in self.blocks[self.trunk_layers:]:
            q = rotary(heads(block.attn.c_q(norm(x))).unsqueeze(2))
            attended = read(q, k, v, pk, pv).squeeze(2)
            x = x + block.attn.c_proj(attended)
            x = x + block.mlp(norm(x))
        return norm(x), z

    def hidden(self, idx, kv_cache=None):
        return self.features(idx,kv_cache)[0]

    def losses(self, x, y, labels):
        hidden, z = self.features(x)
        ntp = self.readout(hidden,y)
        from cut_cross_entropy import linear_cross_entropy
        losses = linear_cross_entropy(z.flatten(1,2), self.lm_head.weight.to(z.dtype),
            labels.flatten(1,2), reduction='none', ignore_index=-1, softcap=15., shift=0,
            filter_eps=None, filter_e_grad=False, filter_c_grad=False,
            accum_e_fp32=True, accum_c_fp32=True)
        return ntp, losses.view_as(labels)
