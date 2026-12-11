"""Bidirectional encoder for parallel prediction from a history-only public API."""
from pathlib import Path
import tarfile

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.future_bert_protocol import FutureBertConfig, HISTORY, HORIZON, WINDOW


class EncoderBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.head_dim = c.width // c.heads
        self.norm_attn = nn.LayerNorm(c.width, bias=False)
        self.norm_ffn = nn.LayerNorm(c.width, bias=False)
        self.qkv = nn.Linear(c.width, 3*c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.up = nn.Linear(c.width, c.ffn_width, bias=False)
        self.down = nn.Linear(c.ffn_width, c.width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm_attn(x)).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0.)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, length, width))
        return x + self.down(F.gelu(self.up(self.norm_ffn(x)), approximate='tanh'))


class FutureBert(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or FutureBertConfig()
        c = self.config
        self.mask_id = c.vocab_size
        self.token_embedding = nn.Embedding(c.vocab_size + 1, c.width)
        self.position_embedding = nn.Embedding(WINDOW, c.width)
        self.layers = nn.Sequential(*(EncoderBlock(c) for _ in range(c.layers)))
        self.norm = nn.LayerNorm(c.width, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)

    @property
    def output_weight(self):
        # The extra MASK row is input-only; all tokenizer classes share their input rows.
        return self.token_embedding.weight[:self.mask_id]

    def masked_input_ids(self, history_ids):
        if history_ids.ndim != 2 or history_ids.shape[1] != HISTORY:
            raise ValueError(f'Expected [B, {HISTORY}] history token IDs')
        masks = history_ids.new_full((len(history_ids), HORIZON), self.mask_id)
        return torch.cat((history_ids, masks), dim=1)

    def encode(self, history_ids):
        ids = self.masked_input_ids(history_ids)
        x = self.token_embedding(ids) + self.position_embedding.weight
        return self.norm(self.layers(x))

    def prediction_hidden(self, history_ids):
        """Return [B, 128, 256] in increasing future-offset order."""
        return self.encode(history_ids)[:, HISTORY:].contiguous()

    def forward(self, history_ids):
        return F.linear(self.prediction_hidden(history_ids), self.output_weight)

    def target_losses(self, history_ids, labels, reduction='mean'):
        from cut_cross_entropy import linear_cross_entropy
        hidden = self.prediction_hidden(history_ids)
        if labels.shape != hidden.shape[:2]:
            raise ValueError('Expected one future target per MASK')
        # Use the repository's full-vocabulary fused CE, with neither shifting nor gradient filtering.
        dtype = torch.bfloat16 if hidden.is_cuda else hidden.dtype
        return linear_cross_entropy(hidden.to(dtype), self.output_weight.to(dtype), labels.contiguous(),
                                    reduction=reduction, shift=0, filter_eps=None,
                                    filter_e_grad=False, filter_c_grad=False,
                                    accum_e_fp32=True, accum_c_fp32=True)

    @classmethod
    def from_checkpoint(cls, path, *, device='cpu', selection='final'):
        """Load an exported .pt or the Condor checkpoint .tar for frozen feature extraction."""
        if selection not in ('best', 'final'):
            raise ValueError('selection must be best or final')
        path = Path(path)
        if path.suffix == '.tar':
            with tarfile.open(path, 'r:') as archive:
                with archive.extractfile(f'checkpoints/{selection}.pt') as f:
                    state = torch.load(f, map_location='cpu', weights_only=True)
        else:
            state = torch.load(path, map_location='cpu', weights_only=True)
        if state['format'] != 'nanochat-future-bert-v1':
            raise ValueError('Expected a future-block BERT inference checkpoint')
        model = cls(FutureBertConfig(**state['model_config']))
        model.load_state_dict(state['model'])
        return model.to(device).requires_grad_(False).eval()
