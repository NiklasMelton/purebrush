"""
Standalone From-Scratch Text Encoder T (~13.8M, 6L d=384 d_ff=1024, 8k BPE)
+ Training-Only Scratch Vision Tower for Contrastive InfoNCE Pretraining.

Zero pretrained models:
  - 8,192-vocab BPE tokenizer trained directly on the dHash-deduped training split captions
    across all 3 granularities (caption_short, caption_medium, caption_detailed).
  - Text Encoder T (~13.8M params) is deployed at inference and jointly fine-tuned with Planner P.
  - ContrastiveVisionTower is used ONLY for InfoNCE pretraining of T and discarded afterward.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from paintgpt.model import RMSNorm


@dataclass
class TextEncoderConfig:
    vocab_size: int = 8192
    max_seq_len: int = 96
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    dropout: float = 0.05
    proj_dim: int = 384  # contrastive projection dim


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.05):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, key_padding_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: (B, T) bool where True = valid token
            attn_mask = key_padding_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.ff(self.norm2(x))


class PaintGPTTextEncoder(nn.Module):
    """~13.8M standalone bidirectional text encoder (6L d=384 d_ff=1024, 8k BPE)."""

    def __init__(self, cfg: TextEncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_seq_len, cfg.d_model))
        self.blocks = nn.ModuleList(
            [EncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)
        # Lightweight attention pooling for contrastive pretraining & global conditioning
        self.pool_q = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.pool_proj = nn.Linear(cfg.d_model, cfg.proj_dim, bias=False)

        self.apply(self._init_weights)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.pool_q, mean=0.0, std=0.02)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        x = self.tok_emb(input_ids) + self.pos_emb[:, :T, :]
        for blk in self.blocks:
            x = blk(x, key_padding_mask=attention_mask)
        seq_feats = self.norm_f(x)

        # Masked attention pooling -> pooled embedding
        q = self.pool_q.expand(B, -1, -1)
        scores = torch.bmm(q, seq_feats.transpose(1, 2)) / math.sqrt(self.cfg.d_model)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.unsqueeze(1), -1e4)
        w = F.softmax(scores, dim=-1)
        pooled = torch.bmm(w, seq_feats).squeeze(1)
        pooled = self.pool_proj(pooled)
        return seq_feats, pooled


class ContrastiveVisionTower(nn.Module):
    """
    Training-only scratch Vision Encoder (256x256 -> 16x16 patches -> 6L d=384 ViT)
    for InfoNCE contrastive pretraining of PaintGPTTextEncoder. Discarded at inference.
    """

    def __init__(self, d_model=384, n_layers=6, n_heads=6, d_ff=1024, proj_dim=384, dropout=0.05):
        super().__init__()
        # Multi-stage conv stem (256 -> 128 -> 64 -> 32 -> 16) preserves fine focal edges better than 16x16 linear patch
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, d_model, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 256, d_model))
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.pool_q = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pool_proj = nn.Linear(d_model, proj_dim, bias=False)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.pool_q, mean=0.0, std=0.02)

    def forward(self, x):
        f = self.stem(x).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            f = blk(f)
        f = self.norm_f(f)
        B = f.shape[0]
        q = self.pool_q.expand(B, -1, -1)
        w = F.softmax(torch.bmm(q, f.transpose(1, 2)) / math.sqrt(f.shape[-1]), dim=-1)
        pooled = torch.bmm(w, f).squeeze(1)
        return self.pool_proj(pooled)


class ContrastivePretrainer(nn.Module):
    """Symmetric InfoNCE wrapper over PaintGPTTextEncoder + ContrastiveVisionTower."""

    def __init__(self, text_cfg: TextEncoderConfig):
        super().__init__()
        self.text_encoder = PaintGPTTextEncoder(text_cfg)
        self.vision_encoder = ContrastiveVisionTower(
            d_model=text_cfg.d_model,
            n_layers=6,
            n_heads=text_cfg.n_heads,
            d_ff=text_cfg.d_ff,
            proj_dim=text_cfg.proj_dim,
            dropout=text_cfg.dropout,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, images, input_ids, attention_mask):
        _, t_emb = self.text_encoder(input_ids, attention_mask)
        v_emb = self.vision_encoder(images)
        t_emb = F.normalize(t_emb.float(), dim=-1)
        v_emb = F.normalize(v_emb.float(), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return v_emb, t_emb, scale
