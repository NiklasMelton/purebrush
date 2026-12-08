"""
PaintGPT (~58M parameters): Autoregressive drawing.js Transformer conditioned on
token-level SigLIP 2 text embeddings via Cross-Attention + RoPE + SwiGLU + RMSNorm + CFG.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from paintgpt.tokenizer import BOS, EOS, PAD, VOCAB_SIZE, GrammarStateMachine


@dataclass
class PaintGPTConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 2048
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    d_ff: int = 1536
    text_dim: int = 1152
    dropout: float = 0.05


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def build_rope_cache(max_len, head_dim, device, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    D2 = x.shape[-1] // 2
    x1, x2 = x[..., :D2], x[..., D2:]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, kv_cache=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
            is_causal = (T > 1)
        else:
            is_causal = True
        new_cache = (k, v) if use_cache else None

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class CrossAttention(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.kv_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, ctx, ctx_mask=None, ctx_kv=None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if ctx_kv is not None:
            k, v = ctx_kv
        else:
            S = ctx.shape[1]
            k, v = self.kv_proj(ctx).chunk(2, dim=-1)
            k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if ctx_mask is not None:
            # ctx_mask: (B, S) bool where True = valid token
            attn_mask = ctx_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.w12 = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class Block(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = CrossAttention(cfg)
        self.norm3 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg)

    def forward(self, x, cos, sin, ctx, ctx_mask=None, kv_cache=None, ctx_kv=None, use_cache=False):
        h, new_kv = self.self_attn(self.norm1(x), cos, sin, kv_cache=kv_cache, use_cache=use_cache)
        x = x + h
        h_c, new_ctx_kv = self.cross_attn(self.norm2(x), ctx, ctx_mask=ctx_mask, ctx_kv=ctx_kv)
        x = x + h_c
        x = x + self.ff(self.norm3(x))
        return x, new_kv, new_ctx_kv


class PaintGPT(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model, bias=False),
            RMSNorm(cfg.d_model),
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "out_proj.weight", "w3.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, seq_len, device, offset=0):
        need = offset + seq_len
        if self.rope_cos is None or self.rope_cos.shape[0] < need or self.rope_cos.device != device:
            cos, sin = build_rope_cache(max(need, self.cfg.max_seq_len), self.cfg.d_model // self.cfg.n_heads, device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[offset : offset + seq_len], self.rope_sin[offset : offset + seq_len]

    def forward(self, idx, text_feats, text_mask=None, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        ctx = self.text_proj(text_feats.to(x.dtype))
        cos, sin = self._get_rope(T, idx.device, offset=0)
        for blk in self.blocks:
            x, _, _ = blk(x, cos, sin, ctx, ctx_mask=text_mask)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD)
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        text_feats,
        text_mask,
        uncond_feats=None,
        uncond_mask=None,
        max_new_tokens=1900,
        temperature=0.85,
        top_p=0.92,
        cfg_scale=2.5,
        use_grammar=True,
    ):
        """Fast KV-cached CFG autoregressive generation with optional exact drawing.js grammar constraint."""
        device = text_feats.device
        B = text_feats.shape[0]
        use_cfg = (uncond_feats is not None and cfg_scale > 1.0)

        if use_cfg:
            ctx_all = self.text_proj(torch.cat([text_feats, uncond_feats], dim=0).to(self.tok_emb.weight.dtype))
            mask_all = torch.cat([text_mask, uncond_mask], dim=0) if text_mask is not None else None
            B_eff = 2 * B
        else:
            ctx_all = self.text_proj(text_feats.to(self.tok_emb.weight.dtype))
            mask_all = text_mask
            B_eff = B

        cur = torch.full((B, 1), BOS, dtype=torch.long, device=device)
        out = [cur]
        kv_caches = [None] * len(self.blocks)
        ctx_kvs = [None] * len(self.blocks)
        fsms = [GrammarStateMachine() for _ in range(B)] if use_grammar else None
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for step in range(max_new_tokens):
            inp = torch.cat([cur, cur], dim=0) if use_cfg else cur
            x = self.tok_emb(inp)
            cos, sin = self._get_rope(1, device, offset=step)
            for li, blk in enumerate(self.blocks):
                x, kv_caches[li], ctx_kvs[li] = blk(
                    x, cos, sin, ctx_all, ctx_mask=mask_all, kv_cache=kv_caches[li], ctx_kv=ctx_kvs[li], use_cache=True
                )
            logits = self.lm_head(self.norm_f(x))[:, -1, :].float()  # (B_eff, V)
            if use_cfg:
                l_cond, l_uncond = logits[:B], logits[B:]
                logits = l_uncond + cfg_scale * (l_cond - l_uncond)

            # Enforce grammar mask so 100% of outputs are valid drawing.js
            if fsms is not None:
                gmask = torch.full_like(logits, float("-inf"))
                for bi, fsm in enumerate(fsms):
                    if finished[bi]:
                        gmask[bi, PAD] = 0.0
                    else:
                        for lo, hi in fsm.allowed_ranges():
                            gmask[bi, lo : hi + 1] = 0.0
                logits = logits + gmask

            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    cutoff = cum_p > top_p
                    cutoff[..., 1:] = cutoff[..., :-1].clone()
                    cutoff[..., 0] = False
                    sorted_p = sorted_p.masked_fill(cutoff, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    pick = torch.multinomial(sorted_p, 1)
                    nxt = sorted_idx.gather(-1, pick)
                else:
                    nxt = torch.multinomial(probs, 1)

            nxt = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, PAD), nxt)
            out.append(nxt)
            for bi in range(B):
                if not finished[bi]:
                    t_val = int(nxt[bi, 0].item())
                    if fsms is not None:
                        fsms[bi].step(t_val)
                    if t_val == EOS:
                        finished[bi] = True
            cur = nxt
            if finished.all():
                break

        return torch.cat(out, dim=1)
