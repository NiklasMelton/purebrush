"""
PaintGPT (Dual-Mode Spatial-Plan + Text Autoregressive drawing.js Transformer):
  - Near-lossless tokenizer v3 (16x16x16 1-token RGB, 201x201 0.5-unit grid, 8-bucket opacity, 6-bucket pressure)
  - Joint Cross-Attention over 256 SigLIP 2 (16x16) spatial visual-plan patches + 64 SigLIP 2 text tokens
  - Learned 2D spatial patch positional bias + modality embeddings + 20% image-plan dropout (supports BOTH
    Visual-Plan-to-Vector AND pure Text-to-Vector in a single checkpoint!)
  - RoPE + SwiGLU + RMSNorm + optional activation checkpointing + KV-cached grammar-safe CFG generation.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from paintgpt.tokenizer import (
    BOS, COLOR_BASE, DIR_BASE, DY_BASE, DELTA_MAX, EOS, PAD, PRESS_BASE,
    PRESS_BUCKETS, VOCAB_SIZE, X_BASE, GrammarStateMachine, build_token_geom_features,
)


def interpolate_img_pos_state_dict(state_dict, target_patches: int):
    """Interpolate 2D learned img_pos (1, old_n, D) -> (1, target_patches, D) via bicubic when upgrading grid res."""
    if "img_pos" not in state_dict:
        return state_dict
    pos = state_dict["img_pos"]
    old_n = pos.shape[1]
    if old_n == target_patches:
        return state_dict
    old_g = int(round(math.sqrt(old_n)))
    new_g = int(round(math.sqrt(target_patches)))
    if old_g * old_g != old_n or new_g * new_g != target_patches:
        raise ValueError(f"Non-square img_pos interpolation: {old_n} -> {target_patches}")
    d = pos.shape[2]
    pos_2d = pos.float().transpose(1, 2).reshape(1, d, old_g, old_g)
    pos_new = F.interpolate(pos_2d, size=(new_g, new_g), mode="bicubic", align_corners=False)
    pos_new = pos_new.reshape(1, d, target_patches).transpose(1, 2).to(pos.dtype)
    sd = dict(state_dict)
    sd["img_pos"] = pos_new
    return sd


def adapt_fpn_state_dict(state_dict, target_in_ch: int):
    """Expand pixel_fpn.s1.0.weight from 3 -> 9 channels when warm-starting Pass-2 Residual Refiner from Pass-1."""
    k = "pixel_fpn.s1.0.weight"
    if k not in state_dict:
        return state_dict
    w = state_dict[k]
    if w.shape[1] == target_in_ch:
        return state_dict
    if w.shape[1] == 3 and target_in_ch == 9:
        out = torch.empty((w.shape[0], 9, w.shape[2], w.shape[3]), dtype=w.dtype, device=w.device)
        out[:, :3] = w
        nn.init.normal_(out[:, 3:], mean=0.0, std=0.005)
        sd = dict(state_dict)
        sd[k] = out
        return sd
    raise ValueError(f"Unsupported fpn_in_ch adaptation: {w.shape[1]} -> {target_in_ch}")


@dataclass
class PaintGPTConfig:
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 6656
    d_model: int = 768
    n_layers: int = 18
    n_heads: int = 12
    d_ff: int = 2048
    text_dim: int = 1152
    img_dim: int = 1152
    img_patches: int = 256   # 16x16 or 27x27 (729) or 32x32 (1024) spatial grid
    use_pixel_fpn: bool = False  # Trainable multi-scale pixel Conv/FPN fused into the spatial grid
    fpn_in_ch: int = 3       # 3 for Pass 1 (Target RGB), 9 for unified [Target, Canvas, Target-Canvas]
    n_vis_layers: int = 0    # Optional global ViT encoder layers over FPN tokens (4L = +10M from reserve)
    dropout: float = 0.05


class ResConvBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(16, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.net(x)


class PixelFPNStem(nn.Module):
    """
    Lightweight trainable multi-scale RGB Conv/FPN stem:
      384x384 -> 192 -> 96 -> 48 (256ch) -> 24 (384ch), fused onto the exact (grid x grid)
      spatial token lattice to supply pixel-accurate edge/color cues alongside frozen SigLIP 2.
    """

    def __init__(self, in_ch=3, d_model=768, grid=27):
        super().__init__()
        self.grid = int(grid)
        self.s1 = nn.Sequential(nn.Conv2d(in_ch, 64, 3, stride=2, padding=1, bias=False), ResConvBlock(64))
        self.s2 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False), ResConvBlock(128))
        self.s3 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False), ResConvBlock(256))
        self.s4 = nn.Sequential(nn.Conv2d(256, 384, 3, stride=2, padding=1, bias=False), ResConvBlock(384))
        self.fuse = nn.Conv2d(256 + 384, d_model, kernel_size=1, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, pixel_values):
        x = self.s1(pixel_values)
        x = self.s2(x)
        f3 = self.s3(x)  # (B, 256, ~48, ~48)
        f4 = self.s4(f3)  # (B, 384, ~24, ~24)
        p3 = F.adaptive_avg_pool2d(f3, (self.grid, self.grid))
        p4 = F.interpolate(f4, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        out = self.fuse(torch.cat([p3, p4], dim=1))  # (B, d_model, grid, grid)
        toks = out.flatten(2).transpose(1, 2).contiguous()  # (B, grid*grid, d_model)
        return self.norm(toks)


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


class VisEncoderBlock(nn.Module):
    """Bidirectional global self-attention block over 32x32 FPN tokens."""

    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg)

    def forward(self, x):
        B, S, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, S, C))
        return x + self.ff(self.norm2(x))


class PaintGPT(nn.Module):
    def __init__(self, cfg: PaintGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.register_buffer("tok_geom", torch.from_numpy(build_token_geom_features()), persistent=False)
        self.geom_proj = nn.Linear(8, cfg.d_model, bias=False)

        # Text conditioning projector
        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model, bias=False),
            RMSNorm(cfg.d_model),
        )
        # Spatial visual-plan conditioning projector + learned 2D patch positional embeddings
        self.img_proj = nn.Sequential(
            nn.Linear(cfg.img_dim, cfg.d_model, bias=False),
            RMSNorm(cfg.d_model),
        )
        self.img_pos = nn.Parameter(torch.zeros(1, cfg.img_patches, cfg.d_model))
        self.mod_text = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.mod_img = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        if cfg.use_pixel_fpn:
            g_side = int(round(math.sqrt(cfg.img_patches)))
            self.pixel_fpn = PixelFPNStem(in_ch=cfg.fpn_in_ch, d_model=cfg.d_model, grid=g_side)
            self.fpn_scale = nn.Parameter(torch.tensor(0.10))
            self.vis_blocks = nn.ModuleList([VisEncoderBlock(cfg) for _ in range(cfg.n_vis_layers)])
            self.vis_norm = RMSNorm(cfg.d_model) if cfg.n_vis_layers > 0 else nn.Identity()
        else:
            self.pixel_fpn = None
            self.fpn_scale = None
            self.vis_blocks = nn.ModuleList()
            self.vis_norm = nn.Identity()

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.apply(self._init_weights)
        nn.init.normal_(self.geom_proj.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.img_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.mod_text, mean=0.0, std=0.02)
        nn.init.normal_(self.mod_img, mean=0.0, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "out_proj.weight", "w3.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        if self.pixel_fpn is not None:
            # Use full-scale init when standalone FPN+ViT (n_vis_layers > 0); tiny residual init when SigLIP sidecar
            std_fuse = 0.02 if cfg.n_vis_layers > 0 else 0.002
            nn.init.normal_(self.pixel_fpn.fuse.weight, mean=0.0, std=std_fuse)

        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self.grad_checkpointing = False

    def _eff_emb_weight(self):
        return self.tok_emb.weight + self.geom_proj(self.tok_geom.to(self.tok_emb.weight.dtype))

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, seq_len, device, offset=0):
        need = offset + seq_len
        if self.rope_cos is None or self.rope_cos.shape[0] < need or self.rope_cos.device != device:
            cos, sin = build_rope_cache(max(need, self.cfg.max_seq_len), self.cfg.d_model // self.cfg.n_heads, device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[offset : offset + seq_len], self.rope_sin[offset : offset + seq_len]

    def _build_ctx(self, text_feats=None, text_mask=None, img_feats=None, img_mask=None, pixel_values=None, dtype=torch.bfloat16):
        parts_ctx = []
        parts_mask = []

        # Visual spatial stream: supports SigLIP+FPN, SigLIP-only, OR FPN-only (img_feats is None)
        has_img_feats = img_feats is not None
        has_fpn = (self.pixel_fpn is not None and pixel_values is not None)
        if has_img_feats or has_fpn:
            if has_img_feats:
                B_i, N_i = img_feats.shape[0], img_feats.shape[1]
                dev_i = img_feats.device
                if img_mask is None:
                    img_mask = torch.ones((B_i, N_i), dtype=torch.bool, device=dev_i)
                ctx_i = self.img_proj(img_feats.to(dtype)) + self.img_pos[:, :N_i, :].to(dtype) + self.mod_img.to(dtype)
                if has_fpn:
                    fpn_toks = self.pixel_fpn(pixel_values.to(dtype))
                    fpn_toks = fpn_toks * img_mask.unsqueeze(-1).to(fpn_toks.dtype)
                    ctx_i = ctx_i + self.fpn_scale.to(dtype) * fpn_toks
            else:
                fpn_toks = self.pixel_fpn(pixel_values.to(dtype))
                B_i, N_i = fpn_toks.shape[0], fpn_toks.shape[1]
                dev_i = fpn_toks.device
                if img_mask is None:
                    img_mask = torch.ones((B_i, N_i), dtype=torch.bool, device=dev_i)
                ctx_i = fpn_toks + self.img_pos[:, :N_i, :].to(dtype) + self.mod_img.to(dtype)
                for vblk in self.vis_blocks:
                    if self.grad_checkpointing and self.training:
                        ctx_i = grad_ckpt(vblk, ctx_i, use_reentrant=False)
                    else:
                        ctx_i = vblk(ctx_i)
                ctx_i = self.vis_norm(ctx_i)
                ctx_i = ctx_i * img_mask.unsqueeze(-1).to(dtype)
            parts_ctx.append(ctx_i)
            parts_mask.append(img_mask)

        if text_feats is not None:
            ctx_t = self.text_proj(text_feats.to(dtype)) + self.mod_text.to(dtype)
            if text_mask is None:
                text_mask = torch.ones((text_feats.shape[0], text_feats.shape[1]), dtype=torch.bool, device=text_feats.device)
            parts_ctx.append(ctx_t)
            parts_mask.append(text_mask)

        if not parts_ctx:
            raise ValueError("_build_ctx requires at least one of text_feats, img_feats, or pixel_values")
        if len(parts_ctx) == 1:
            return parts_ctx[0], parts_mask[0]
        return torch.cat(parts_ctx, dim=1), torch.cat(parts_mask, dim=1)

    def forward(self, idx, text_feats, text_mask=None, img_feats=None, img_mask=None, pixel_values=None, targets=None, loss_weights=None):
        B, T = idx.shape
        eff_w = self._eff_emb_weight()
        x = F.embedding(idx, eff_w)
        ctx, ctx_mask = self._build_ctx(text_feats, text_mask, img_feats, img_mask, pixel_values=pixel_values, dtype=x.dtype)
        cos, sin = self._get_rope(T, idx.device, offset=0)

        if self.grad_checkpointing and self.training:
            for blk in self.blocks:
                def _fn(h_in, b=blk):
                    h_out, _, _ = b(h_in, cos, sin, ctx, ctx_mask=ctx_mask)
                    return h_out
                x = grad_ckpt(_fn, x, use_reentrant=False)
        else:
            for blk in self.blocks:
                x, _, _ = blk(x, cos, sin, ctx, ctx_mask=ctx_mask)

        logits = F.linear(self.norm_f(x), eff_w)
        loss = None
        if targets is not None:
            if loss_weights is not None:
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD, reduction="none"
                ).view_as(targets)
                valid = (targets != PAD).float()
                w = loss_weights.to(per_tok.dtype) * valid.to(per_tok.dtype)
                loss = (per_tok * w).sum() / w.sum().clamp_min(1.0)
            else:
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD)
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        text_feats,
        text_mask,
        uncond_feats=None,
        uncond_mask=None,
        img_feats=None,
        img_mask=None,
        pixel_values=None,
        uncond_img_feats=None,
        uncond_img_mask=None,
        max_new_tokens=6200,
        temperature=0.80,
        top_p=0.92,
        cfg_scale=2.0,
        use_grammar=True,
    ):
        """Fast KV-cached CFG autoregressive generation with exact v3 drawing.js grammar constraint."""
        device = text_feats.device
        B = text_feats.shape[0]
        dtype = self.tok_emb.weight.dtype
        use_cfg = (uncond_feats is not None and cfg_scale > 1.0)

        ctx_cond, mask_cond = self._build_ctx(
            text_feats, text_mask, img_feats, img_mask, pixel_values=pixel_values, dtype=dtype
        )
        if use_cfg:
            if img_feats is not None and uncond_img_feats is None:
                uncond_img_feats = torch.zeros_like(img_feats)
                uncond_img_mask = torch.zeros((B, img_feats.shape[1]), dtype=torch.bool, device=device)
            uncond_pix = torch.zeros_like(pixel_values) if pixel_values is not None else None
            ctx_uncond, mask_uncond = self._build_ctx(
                uncond_feats, uncond_mask, uncond_img_feats, uncond_img_mask, pixel_values=uncond_pix, dtype=dtype
            )
            ctx_all = torch.cat([ctx_cond, ctx_uncond], dim=0)
            mask_all = torch.cat([mask_cond, mask_uncond], dim=0)
        else:
            ctx_all = ctx_cond
            mask_all = mask_cond

        cur = torch.full((B, 1), BOS, dtype=torch.long, device=device)
        out = [cur]
        kv_caches = [None] * len(self.blocks)
        ctx_kvs = [None] * len(self.blocks)
        fsms = [GrammarStateMachine() for _ in range(B)] if use_grammar else None
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        eff_w = self._eff_emb_weight()

        for step in range(max_new_tokens):
            inp = torch.cat([cur, cur], dim=0) if use_cfg else cur
            x = F.embedding(inp, eff_w)
            cos, sin = self._get_rope(1, device, offset=step)
            for li, blk in enumerate(self.blocks):
                x, kv_caches[li], ctx_kvs[li] = blk(
                    x, cos, sin, ctx_all, ctx_mask=mask_all, kv_cache=kv_caches[li], ctx_kv=ctx_kvs[li], use_cache=True
                )
            logits = F.linear(self.norm_f(x), eff_w)[:, -1, :].float()
            if use_cfg:
                l_cond, l_uncond = logits[:B], logits[B:]
                logits = l_uncond + cfg_scale * (l_cond - l_uncond)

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

    @torch.inference_mode()
    def generate_fast(
        self,
        pixel_values,
        max_new_tokens=3180,
        temperature=0.60,
        top_p=0.92,
    ):
        """
        Zero-CPU-sync static-KV-cache + LUT Grammar FSM generation for FPN-only Stage-2 Painter V.
        """
        from paintgpt.stroke_codec import build_grammar_lut

        device = pixel_values.device
        B = pixel_values.shape[0]
        dtype = self.tok_emb.weight.dtype

        if not hasattr(self, "_fsm_mask") or self._fsm_mask.device != device:
            am, ns, st, dn = build_grammar_lut()
            self._fsm_mask = torch.from_numpy(am).to(device)
            self._fsm_next = torch.from_numpy(ns).long().to(device)
            self._fsm_start = int(st)
            self._fsm_done = int(dn)

        ctx, ctx_mask = self._build_ctx(text_feats=None, pixel_values=pixel_values, dtype=dtype)
        ctx_kvs = []
        for blk in self.blocks:
            S = ctx.shape[1]
            k, v = blk.cross_attn.kv_proj(ctx).chunk(2, dim=-1)
            k = k.view(B, S, blk.cross_attn.n_heads, blk.cross_attn.head_dim).transpose(1, 2).contiguous()
            v = v.view(B, S, blk.cross_attn.n_heads, blk.cross_attn.head_dim).transpose(1, 2).contiguous()
            ctx_kvs.append((k, v))

        head_dim = self.cfg.d_model // self.cfg.n_heads
        k_caches = [torch.empty((B, self.cfg.n_heads, max_new_tokens + 1, head_dim), device=device, dtype=dtype) for _ in range(len(self.blocks))]
        v_caches = [torch.empty((B, self.cfg.n_heads, max_new_tokens + 1, head_dim), device=device, dtype=dtype) for _ in range(len(self.blocks))]
        cos_all, sin_all = self._get_rope(max_new_tokens + 1, device, offset=0)

        eff_w = self._eff_emb_weight()
        out = torch.full((B, max_new_tokens + 1), PAD, dtype=torch.long, device=device)
        out[:, 0] = BOS
        cur = out[:, 0:1]
        fsm_state = torch.full((B,), self._fsm_start, dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            x = F.embedding(cur, eff_w)
            cos = cos_all[step : step + 1]
            sin = sin_all[step : step + 1]
            for li, blk in enumerate(self.blocks):
                h_n = blk.norm1(x)
                q, k, v = blk.self_attn.qkv(h_n).chunk(3, dim=-1)
                q = apply_rope(q.view(B, 1, blk.self_attn.n_heads, head_dim).transpose(1, 2), cos, sin)
                k = apply_rope(k.view(B, 1, blk.self_attn.n_heads, head_dim).transpose(1, 2), cos, sin)
                v = v.view(B, 1, blk.self_attn.n_heads, head_dim).transpose(1, 2)
                k_caches[li][:, :, step : step + 1, :] = k
                v_caches[li][:, :, step : step + 1, :] = v
                y = F.scaled_dot_product_attention(q, k_caches[li][:, :, : step + 1, :], v_caches[li][:, :, : step + 1, :])
                x = x + blk.self_attn.proj(y.transpose(1, 2).contiguous().view(B, 1, self.cfg.d_model))

                q2 = blk.cross_attn.q_proj(blk.norm2(x)).view(B, 1, blk.cross_attn.n_heads, head_dim).transpose(1, 2)
                ck, cv = ctx_kvs[li]
                y2 = F.scaled_dot_product_attention(q2, ck, cv)
                x = x + blk.cross_attn.out_proj(y2.transpose(1, 2).contiguous().view(B, 1, self.cfg.d_model))
                x = x + blk.ff(blk.norm3(x))

            logits = F.linear(self.norm_f(x), eff_w)[:, -1, :].float()
            mask = self._fsm_mask[fsm_state]
            logits = logits.masked_fill(~mask, -1e9)

            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    cutoff = cum_p > top_p
                    cutoff[..., 1:] = cutoff[..., :-1].clone()
                    cutoff[..., 0] = False
                    sorted_p = sorted_p.masked_fill(cutoff, 0.0)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    nxt = sorted_idx.gather(-1, torch.multinomial(sorted_p, 1))
                else:
                    nxt = torch.multinomial(probs, 1)

            done_mask = (fsm_state == self._fsm_done)
            nxt = torch.where(done_mask.unsqueeze(-1), torch.full_like(nxt, PAD), nxt)
            out[:, step + 1] = nxt.squeeze(1)
            fsm_state = torch.where(done_mask, fsm_state, self._fsm_next[fsm_state, nxt.squeeze(1)])
            cur = nxt
            if (step + 1) % 64 == 0 and (fsm_state == self._fsm_done).all():
                return out[:, : step + 2]

        return out
