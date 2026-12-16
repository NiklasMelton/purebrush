"""
Stage-2 Primary Architecture: Stroke-Level Conditional Autoregressive Vector Painter (~45M).

Architecture:
  - PixelFPNStem (9-ch [Target, Canvas, Target-Canvas] at 256^2 -> 32x32 = 1,024 spatial tokens, 5.79M)
  - 8L d=512 d_ff=1368 Global Stroke Transformer (RoPE, SwiGLU, RMSNorm, Cross-Attn to FPN)
  - Global stroke heads: prim(4), layer(3), grad_dir(5), color0(4096), color1(4096), soft(5),
    weight(4), opac(8), has_pressure(2), press_mag(6), anchor_x(201), anchor_y(201), n_verts(25)
  - Conditional Local Vertex-Slot Decoder: 2-layer Transformer (d=256, 4 heads) with self-attention
    across all 24 vertex slots, conditioned on global hidden state + sampled stroke attributes,
    predicting 201-bin (x, y) grid coordinates in canonical top-left-most clockwise order.

Emits canonical stroke records -> `stroke_records_to_v3_tokens` -> `decode_tokens` (100% valid drawing.js v1).
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from paintgpt.model import PixelFPNStem, RMSNorm, apply_rope, build_rope_cache
from paintgpt.stroke_codec import PRIM_CURVED, PRIM_EOS, PRIM_FILL_FLAT, PRIM_FILL_GRAD


@dataclass
class StrokePainterConfig:
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1368
    fpn_in_ch: int = 9
    fpn_grid: int = 32
    n_vis_layers: int = 0   # Optional global ViT encoder layers over 32x32 FPN tokens (4L ≈ +10M from reserve)
    max_strokes: int = 320
    max_verts: int = 24
    local_d: int = 256
    local_layers: int = 2
    local_heads: int = 4
    dropout: float = 0.05


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.05):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class StrokeTransformerBlock(nn.Module):
    def __init__(self, cfg: StrokePainterConfig):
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
        self.cq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ckv = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.cq_norm = RMSNorm(self.head_dim)
        self.ck_norm = RMSNorm(self.head_dim)
        self.cproj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm3 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def precompute_ctx_kv(self, ctx):
        B, S, _ = ctx.shape
        k, v = self.ckv(ctx).chunk(2, dim=-1)
        k = self.ck_norm(k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)).contiguous()
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def forward(self, x, cos, sin, ctx):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_rope(self.q_norm(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        k = apply_rope(self.k_norm(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

        S = ctx.shape[1]
        q2 = self.cq_norm(self.cq(self.norm2(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2))
        k2, v2 = self.ckv(ctx).chunk(2, dim=-1)
        k2 = self.ck_norm(k2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2))
        v2 = v2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        y2 = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.cproj(y2.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.ff(self.norm3(x))

    def decode_step(self, x, cos, sin, k_cache, v_cache, pos, ctx_k, ctx_v):
        B, _, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_rope(self.q_norm(q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        k = apply_rope(self.k_norm(k.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)), cos, sin)
        v = v.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_cache[:, :, pos : pos + 1, :] = k
        v_cache[:, :, pos : pos + 1, :] = v
        y = F.scaled_dot_product_attention(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :])
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, 1, C))

        q2 = self.cq_norm(self.cq(self.norm2(x)).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2))
        y2 = F.scaled_dot_product_attention(q2, ctx_k, ctx_v)
        x = x + self.cproj(y2.transpose(1, 2).contiguous().view(B, 1, C))
        return x + self.ff(self.norm3(x))


class LocalVertexBlock(nn.Module):
    def __init__(self, d_local, n_heads, dropout=0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_local // n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(d_local)
        self.qkv = nn.Linear(d_local, 3 * d_local, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_local, d_local, bias=False)
        self.norm2 = RMSNorm(d_local)
        self.ff = SwiGLU(d_local, d_local * 2, dropout=dropout)

    def forward(self, x):
        B, V, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, V, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, V, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, V, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, V, C))
        return x + self.ff(self.norm2(x))


def sample_fpn_at_coords(fpn_map, gx, gy):
    """
    Bilinearly sample (B, D, H, W) FPN feature map at half-unit grid coords gx, gy in [0..200].
    gx, gy: (B, ...) integer or float tensors. Returns (B, ..., D).
    """
    B, D, H, W = fpn_map.shape
    orig_shape = gx.shape[1:]
    nx = (gx.float() / 100.0) - 1.0  # [-1, 1]
    ny = (gy.float() / 100.0) - 1.0
    grid = torch.stack([nx, ny], dim=-1).view(B, -1, 1, 2)  # (B, N, 1, 2)
    sampled = F.grid_sample(fpn_map.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
    # sampled: (B, D, N, 1) -> (B, ..., D)
    return sampled.squeeze(-1).transpose(1, 2).reshape(B, *orig_shape, D)


class ConditionalVertexSlotDecoder(nn.Module):
    """
    Spatial-Grounded Causal Intra-Stroke Vertex AR Micro-Decoder (2L d=256, FP32-safe).
    Slot k (0..V-2) attends causally to previous vertices 0..k AND reads the local FPN feature
    at (vx[k], vy[k]) via bilinear grid_sample, predicting relative deltas:
      dx_k in [-100, +100] (201 classes), then dy_k conditioned on dx_k!
    Eliminates both (x, y) independence mode-collapse and global-coordinate jumps.
    """

    def __init__(self, d_global=512, d_local=256, n_layers=2, n_heads=4, max_verts=24, dropout=0.05):
        super().__init__()
        self.max_verts = max_verts
        self.cond_proj = nn.Linear(d_global, d_local, bias=False)
        self.fpn_v_proj = nn.Linear(d_global, d_local, bias=False)
        self.vx_emb = nn.Embedding(201, d_local)
        self.vy_emb = nn.Embedding(201, d_local)
        self.dx_cond_emb = nn.Embedding(401, d_local)
        self.slot_emb = nn.Parameter(torch.zeros(1, max_verts, d_local))
        self.blocks = nn.ModuleList([LocalVertexBlock(d_local, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_local)
        self.head_dx = nn.Linear(d_local, 401)
        self.head_dy = nn.Linear(d_local, 401)
        nn.init.normal_(self.slot_emb, mean=0.0, std=0.02)

    def _encode_seq(self, h_cond, in_vx, in_vy, fpn_v=None):
        L = in_vx.shape[1]
        c = self.cond_proj(h_cond.float()).unsqueeze(1)
        x = c + self.slot_emb[:, :L, :].float() + self.vx_emb(in_vx).float() + self.vy_emb(in_vy).float()
        if fpn_v is not None:
            x = x + self.fpn_v_proj(fpn_v.float())
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, h_cond, in_vx, in_vy, tgt_dx, fpn_v=None):
        """
        Teacher-forced causal forward (in FP32 for V100 stability):
          Returns (dx_logits, dy_logits) where dy_logits is conditioned on tgt_dx!
        """
        with torch.amp.autocast(device_type=h_cond.device.type, enabled=False):
            h = self._encode_seq(h_cond, in_vx, in_vy, fpn_v=fpn_v)
            dx_logits = self.head_dx(h)
            dy_logits = self.head_dy(h + self.dx_cond_emb(tgt_dx))
            return dx_logits, dy_logits

    @torch.inference_mode()
    def sample_verts(self, h_cond, ax, ay, nv, fpn_map=None, temperature=0.0):
        """Autoregressively decode vertices 1..max(nv)-1 via conditional (dx -> dy) deltas."""
        B = h_cond.shape[0]
        max_v = int(nv.max().item())
        vx = torch.zeros((B, self.max_verts), dtype=torch.long, device=h_cond.device)
        vy = torch.zeros((B, self.max_verts), dtype=torch.long, device=h_cond.device)
        vx[:, 0] = ax
        vy[:, 0] = ay
        for k in range(1, max_v):
            fpn_v = sample_fpn_at_coords(fpn_map, vx[:, :k], vy[:, :k]) if fpn_map is not None else None
            with torch.amp.autocast(device_type=h_cond.device.type, enabled=False):
                h = self._encode_seq(h_cond, vx[:, :k], vy[:, :k], fpn_v=fpn_v)[:, -1, :]
                lx = self.head_dx(h)
                if temperature <= 0.0:
                    dx_idx = lx.argmax(dim=-1)
                else:
                    dx_idx = torch.multinomial(F.softmax(lx / temperature, dim=-1), 1).squeeze(-1)
                ly = self.head_dy(h + self.dx_cond_emb(dx_idx))
                if temperature <= 0.0:
                    dy_idx = ly.argmax(dim=-1)
                else:
                    dy_idx = torch.multinomial(F.softmax(ly / temperature, dim=-1), 1).squeeze(-1)
            vx[:, k] = (vx[:, k - 1] + (dx_idx - 200)).clamp(0, 200)
            vy[:, k] = (vy[:, k - 1] + (dy_idx - 200)).clamp(0, 200)
        return vx, vy


class VisEncoderBlock(nn.Module):
    """Bidirectional global self-attention block over 32x32 FPN tokens for full-scene object segmentation."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x):
        B, S, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, S, C))
        return x + self.ff(self.norm2(x))


class StrokePainter(nn.Module):
    """~45M (+10M optional global ViT encoder) Unified 9-Ch FPN-Only Stroke-Level Conditional AR Painter."""

    def __init__(self, cfg: StrokePainterConfig):
        super().__init__()
        self.cfg = cfg
        self.fpn = PixelFPNStem(in_ch=cfg.fpn_in_ch, d_model=cfg.d_model, grid=cfg.fpn_grid)
        self.img_pos = nn.Parameter(torch.zeros(1, cfg.fpn_grid * cfg.fpn_grid, cfg.d_model))
        self.vis_blocks = nn.ModuleList(
            [VisEncoderBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout) for _ in range(cfg.n_vis_layers)]
        )
        self.vis_norm = RMSNorm(cfg.d_model) if cfg.n_vis_layers > 0 else nn.Identity()

        # BOS stroke embedding + optional 4-stage pass embedding + previous-stroke embeddings
        self.bos_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.pass_emb = nn.Embedding(4, cfg.d_model)
        self.prim_emb = nn.Embedding(4, cfg.d_model)
        self.layer_emb = nn.Embedding(3, cfg.d_model)
        self.dir_emb = nn.Embedding(5, cfg.d_model)
        self.c0_emb = nn.Embedding(4096, cfg.d_model)
        self.c1_emb = nn.Embedding(4096, cfg.d_model)
        self.soft_emb = nn.Embedding(5, cfg.d_model)
        self.weight_emb = nn.Embedding(4, cfg.d_model)
        self.opac_emb = nn.Embedding(8, cfg.d_model)
        self.has_press_emb = nn.Embedding(2, cfg.d_model)
        self.press_mag_emb = nn.Embedding(6, cfg.d_model)
        self.ax_emb = nn.Embedding(201, cfg.d_model)
        self.ay_emb = nn.Embedding(201, cfg.d_model)
        self.nv_emb = nn.Embedding(cfg.max_verts + 1, cfg.d_model)
        # Compact geometry summary of previous stroke's vertices (mean/min/max x,y -> d_model)
        self.prev_geom_proj = nn.Linear(6, cfg.d_model, bias=False)

        self.blocks = nn.ModuleList([StrokeTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)

        # Global stroke heads (weight-tied color0/color1 projections save 4M params!)
        self.head_prim = nn.Linear(cfg.d_model, 4)
        self.head_layer = nn.Linear(cfg.d_model, 3)
        self.head_dir = nn.Linear(cfg.d_model, 5)
        self.head_c0 = nn.Linear(cfg.d_model, 4096, bias=False)
        self.head_c0.weight = self.c0_emb.weight
        self.head_c1 = nn.Linear(cfg.d_model, 4096, bias=False)
        self.head_c1.weight = self.c1_emb.weight
        self.head_soft = nn.Linear(cfg.d_model, 5)
        self.head_weight = nn.Linear(cfg.d_model, 4)
        self.head_opac = nn.Linear(cfg.d_model, 8)
        self.head_has_press = nn.Linear(cfg.d_model, 2)
        self.head_press_mag = nn.Linear(cfg.d_model, 6)
        self.head_ax = nn.Linear(cfg.d_model, 201)
        self.head_ay = nn.Linear(cfg.d_model, 201)
        self.head_nv = nn.Linear(cfg.d_model, cfg.max_verts + 1)

        self.vertex_decoder = ConditionalVertexSlotDecoder(
            d_global=cfg.d_model,
            d_local=cfg.local_d,
            n_layers=cfg.local_layers,
            n_heads=cfg.local_heads,
            max_verts=cfg.max_verts,
            dropout=cfg.dropout,
        )

        self.grad_checkpointing = False
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.img_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.bos_emb, mean=0.0, std=0.02)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "cproj.weight", "w3.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.cfg.n_layers))

    def _get_rope(self, seq_len, device):
        if self.rope_cos is None or self.rope_cos.shape[0] < seq_len or self.rope_cos.device != device:
            cos, sin = build_rope_cache(max(seq_len, self.cfg.max_strokes + 8), self.cfg.d_model // self.cfg.n_heads, device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[:seq_len], self.rope_sin[:seq_len]

    def _embed_stroke_attrs(self, prim, layer, dir_idx, c0, c1, soft, weight, opac, has_p, p_mag, ax, ay, nv, geom6=None):
        e = (
            self.prim_emb(prim)
            + self.layer_emb(layer)
            + self.c0_emb(c0)
            + self.soft_emb(soft)
            + self.ax_emb(ax)
            + self.ay_emb(ay)
            + self.nv_emb(nv)
        )
        is_grad = (prim == PRIM_FILL_GRAD).unsqueeze(-1).to(e.dtype)
        is_curv = (prim == PRIM_CURVED).unsqueeze(-1).to(e.dtype)
        e = e + is_grad * (self.dir_emb(dir_idx) + self.c1_emb(c1))
        e = e + is_curv * (self.weight_emb(weight) + self.opac_emb(opac) + self.has_press_emb(has_p) + self.press_mag_emb(p_mag))
        if geom6 is not None:
            e = e + self.prev_geom_proj(geom6.to(e.dtype))
        return e

    def _encode_visual(self, pixel_values_9ch, dtype):
        ctx_raw = self.fpn(pixel_values_9ch.to(dtype))  # (B, G*G, D)
        ctx = ctx_raw + self.img_pos.to(dtype)
        for vblk in self.vis_blocks:
            if self.grad_checkpointing and self.training:
                ctx = grad_ckpt(vblk, ctx, use_reentrant=False)
            else:
                ctx = vblk(ctx)
        ctx = self.vis_norm(ctx)
        B = pixel_values_9ch.shape[0]
        G = self.cfg.fpn_grid
        fpn_map = ctx.transpose(1, 2).reshape(B, self.cfg.d_model, G, G)
        return ctx, fpn_map

    def forward_loss(self, pixel_values_9ch, batch, pass_id=None):
        """
        Teacher-forced forward pass returning total loss & breakdown dict.
        batch keys (all (B, T) long except verts_x/y (B, T, V), valid (B, T) bool, weights (B, T) float):
          prim, layer, dir_idx, c0, c1, soft, weight, opac, has_p, p_mag, ax, ay, nv, verts_x, verts_y, geom6, valid, weights
        """
        B, T = batch["prim"].shape
        device = pixel_values_9ch.device
        dtype = self.bos_emb.dtype

        ctx, fpn_map = self._encode_visual(pixel_values_9ch, dtype)
        if pass_id is not None:
            p_e = self.pass_emb(pass_id.to(device)).to(dtype).unsqueeze(1)  # (B, 1, D)
            ctx = ctx + p_e

        # Shift right: input[0] = BOS (+ pass_emb), input[t] = stroke[t-1]
        prev_emb = self._embed_stroke_attrs(
            batch["prim"][:, :-1], batch["layer"][:, :-1], batch["dir_idx"][:, :-1],
            batch["c0"][:, :-1], batch["c1"][:, :-1], batch["soft"][:, :-1],
            batch["weight"][:, :-1], batch["opac"][:, :-1], batch["has_p"][:, :-1],
            batch["p_mag"][:, :-1], batch["ax"][:, :-1], batch["ay"][:, :-1],
            batch["nv"][:, :-1], geom6=batch["geom6"][:, :-1],
        )
        bos = self.bos_emb.expand(B, 1, -1).to(prev_emb.dtype)
        if pass_id is not None:
            bos = bos + self.pass_emb(pass_id.to(device)).to(prev_emb.dtype).unsqueeze(1)
        x = torch.cat([bos, prev_emb], dim=1)
        cos, sin = self._get_rope(T, device)

        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x = grad_ckpt(blk, x, cos, sin, ctx, use_reentrant=False)
            else:
                x = blk(x, cos, sin, ctx)
        h = self.norm_f(x)  # (B, T, D)

        valid = batch["valid"]  # (B, T) bool (includes EOS step)
        w = batch["weights"].to(h.dtype)  # (B, T)
        prim_t = batch["prim"]
        not_eos = valid & (prim_t != PRIM_EOS)
        is_grad = not_eos & (prim_t == PRIM_FILL_GRAD)
        is_curv = not_eos & (prim_t == PRIM_CURVED)
        has_p_mask = is_curv & (batch["has_p"] == 1)

        def w_ce(logits, target, mask):
            if not mask.any():
                return logits.sum() * 0.0
            per = F.cross_entropy(logits[mask].float(), target[mask], reduction="none")
            mw = w[mask].float()
            return (per * mw).sum() / mw.sum().clamp_min(1.0)

        # Stage A: Autoregressive intra-stroke factorization: prim -> layer -> ax -> ay -> nv
        l_prim = w_ce(self.head_prim(h), prim_t, valid)
        h_l = h + self.prim_emb(prim_t)
        l_layer = w_ce(self.head_layer(h_l), batch["layer"], not_eos)
        h_ax = h_l + self.layer_emb(batch["layer"])
        l_ax = w_ce(self.head_ax(h_ax), batch["ax"], not_eos)
        h_ay = h_ax + self.ax_emb(batch["ax"])
        l_ay = w_ce(self.head_ay(h_ay), batch["ay"], not_eos)
        h_nv = h_ay + self.ay_emb(batch["ay"])
        l_nv = w_ce(self.head_nv(h_nv), batch["nv"], not_eos)

        # Stage B: Condition color & brush attributes on local FPN feature at (ax, ay) + (prim, layer, ax, ay, nv)
        fpn_anchor = sample_fpn_at_coords(fpn_map, batch["ax"], batch["ay"]).to(h.dtype)  # (B, T, D)
        h_attr = h_nv + self.nv_emb(batch["nv"]) + fpn_anchor
        l_c0 = w_ce(self.head_c0(h_attr), batch["c0"], not_eos)
        l_soft = w_ce(self.head_soft(h_attr), batch["soft"], not_eos)
        l_dir = w_ce(self.head_dir(h_attr), batch["dir_idx"], is_grad)
        l_c1 = w_ce(self.head_c1(h_attr), batch["c1"], is_grad)
        l_weight = w_ce(self.head_weight(h_attr), batch["weight"], is_curv)
        l_opac = w_ce(self.head_opac(h_attr), batch["opac"], is_curv)
        l_hp = w_ce(self.head_has_press(h_attr), batch["has_p"], is_curv)
        l_pm = w_ce(self.head_press_mag(h_attr), batch["p_mag"], has_p_mask)

        # Stage C: Spatial-Grounded Causal Intra-Stroke Vertex Micro-Decoder (relative dx -> dy deltas)
        if not_eos.any():
            h_sel = h[not_eos] + fpn_anchor[not_eos]
            cond_attr = self._embed_stroke_attrs(
                prim_t[not_eos], batch["layer"][not_eos], batch["dir_idx"][not_eos],
                batch["c0"][not_eos], batch["c1"][not_eos], batch["soft"][not_eos],
                batch["weight"][not_eos], batch["opac"][not_eos], batch["has_p"][not_eos],
                batch["p_mag"][not_eos], batch["ax"][not_eos], batch["ay"][not_eos],
                batch["nv"][not_eos], geom6=None,
            )
            fpn_v_all = sample_fpn_at_coords(fpn_map, batch["verts_x"][:, :, :-1], batch["verts_y"][:, :, :-1])
            fpn_v_sel = fpn_v_all[not_eos]  # (N, V-1, D)
            tx = batch["verts_x"][not_eos]  # (N, V)
            ty = batch["verts_y"][not_eos]
            nv_sel = batch["nv"][not_eos]   # (N,)
            tgt_dx = (tx[:, 1:] - tx[:, :-1] + 200).clamp(0, 400)
            tgt_dy = (ty[:, 1:] - ty[:, :-1] + 200).clamp(0, 400)
            dx_logits, dy_logits = self.vertex_decoder(h_sel + cond_attr, tx[:, :-1], ty[:, :-1], tgt_dx, fpn_v=fpn_v_sel)
            L = tgt_dx.shape[1]
            slot_idx = torch.arange(1, L + 1, device=device).unsqueeze(0)
            vmask = slot_idx < nv_sel.unsqueeze(1)
            mw_v = w[not_eos].float().unsqueeze(1).expand(-1, L)[vmask]
            lx = (F.cross_entropy(dx_logits[vmask].float(), tgt_dx[vmask], reduction="none") * mw_v).sum() / mw_v.sum().clamp_min(1.0)
            ly = (F.cross_entropy(dy_logits[vmask].float(), tgt_dy[vmask], reduction="none") * mw_v).sum() / mw_v.sum().clamp_min(1.0)
            l_verts = 0.5 * (lx + ly)
        else:
            l_verts = h.sum() * 0.0

        loss = (
            l_prim + l_layer + l_c0 + 0.5 * l_soft
            + l_ax + l_ay + 0.5 * l_nv
            + 0.5 * l_dir + 0.5 * l_c1
            + 0.5 * l_weight + 0.5 * l_opac + 0.5 * l_hp + 0.5 * l_pm
            + 2.5 * l_verts
        )
        stats = {
            "loss": float(loss.item()),
            "prim": float(l_prim.item()),
            "c0": float(l_c0.item()),
            "anchor": float(0.5 * (l_ax.item() + l_ay.item())),
            "verts": float(l_verts.item()),
        }
        return loss, stats

    @torch.inference_mode()
    def generate_strokes(self, pixel_values_9ch, max_strokes=320, temperature=0.0, pass_id=None, force_layer=None):
        """Fast static-KV-cache batch-B generation returning a list of canonical stroke record lists."""
        device = pixel_values_9ch.device
        dtype = self.bos_emb.dtype
        B = pixel_values_9ch.shape[0]
        ctx, fpn_map = self._encode_visual(pixel_values_9ch, dtype)
        p_e = None
        if pass_id is not None:
            pid_t = torch.full((B,), int(pass_id), dtype=torch.long, device=device)
            p_e = self.pass_emb(pid_t).to(dtype).unsqueeze(1)
            ctx = ctx + p_e

        ctx_ks, ctx_vs = [], []
        for blk in self.blocks:
            ck, cv = blk.precompute_ctx_kv(ctx)
            ctx_ks.append(ck)
            ctx_vs.append(cv)

        head_dim = self.cfg.d_model // self.cfg.n_heads
        k_caches = [torch.empty((B, self.cfg.n_heads, max_strokes, head_dim), device=device, dtype=dtype) for _ in range(self.cfg.n_layers)]
        v_caches = [torch.empty((B, self.cfg.n_heads, max_strokes, head_dim), device=device, dtype=dtype) for _ in range(self.cfg.n_layers)]
        cos_all, sin_all = self._get_rope(max_strokes, device)

        def _sample(logits, temp):
            if temp <= 0.0:
                return logits.argmax(dim=-1)
            probs = F.softmax(logits.float() / temp, dim=-1)
            return torch.multinomial(probs, 1).squeeze(-1)

        cur_emb = self.bos_emb.expand(B, 1, -1).to(dtype)
        if p_e is not None:
            cur_emb = cur_emb + p_e
        finished = [False] * B
        out_records = [[] for _ in range(B)]

        for pos in range(max_strokes):
            x = cur_emb
            cos = cos_all[pos : pos + 1]
            sin = sin_all[pos : pos + 1]
            for i, blk in enumerate(self.blocks):
                x = blk.decode_step(x, cos, sin, k_caches[i], v_caches[i], pos, ctx_ks[i], ctx_vs[i])
            h = self.norm_f(x).squeeze(1)

            # Stage A: Autoregressive prim -> layer -> ax -> ay -> nv
            prim = _sample(self.head_prim(h), temperature * 0.6)
            h_l = h + self.prim_emb(prim)
            if force_layer is not None:
                layer = torch.full((B,), int(force_layer), dtype=torch.long, device=device)
            else:
                layer = _sample(self.head_layer(h_l), temperature * 0.4)
            h_ax = h_l + self.layer_emb(layer)
            ax = _sample(self.head_ax(h_ax), temperature)
            h_ay = h_ax + self.ax_emb(ax)
            ay = _sample(self.head_ay(h_ay), temperature)
            h_nv = h_ay + self.ay_emb(ay)
            nv = _sample(self.head_nv(h_nv), temperature * 0.6).clamp(3, self.cfg.max_verts)
            nv = torch.where(prim == PRIM_CURVED, torch.full_like(nv, 4), nv)

            # Stage B: FPN-grounded color & brush attributes at (ax, ay)
            fpn_anchor = sample_fpn_at_coords(fpn_map, ax, ay).to(h.dtype)
            h_attr = h_nv + self.nv_emb(nv) + fpn_anchor
            dir_idx = _sample(self.head_dir(h_attr), temperature * 0.5)
            c0 = _sample(self.head_c0(h_attr), temperature * 0.7)
            c1 = _sample(self.head_c1(h_attr), temperature * 0.7)
            soft = _sample(self.head_soft(h_attr), temperature * 0.5)
            weight = _sample(self.head_weight(h_attr), temperature * 0.5)
            opac = _sample(self.head_opac(h_attr), temperature * 0.5)
            has_p = _sample(self.head_has_press(h_attr), temperature * 0.5)
            p_mag = _sample(self.head_press_mag(h_attr), temperature * 0.5)

            # Stage C: Spatial-grounded causal intra-stroke vertex decoding
            cond_attr = self._embed_stroke_attrs(
                prim, layer, dir_idx, c0, c1, soft, weight, opac, has_p, p_mag, ax, ay, nv, geom6=None
            )
            vx, vy = self.vertex_decoder.sample_verts(
                h + fpn_anchor + cond_attr, ax, ay, nv, fpn_map=fpn_map, temperature=temperature * 0.5
            )

            # Compute geom6 summary for next step's autoregressive input
            geom6 = torch.zeros((B, 6), device=device, dtype=torch.float32)
            for bi in range(B):
                if finished[bi]:
                    continue
                p_i = int(prim[bi].item())
                if p_i == PRIM_EOS:
                    finished[bi] = True
                    continue
                n_v = int(nv[bi].item())
                xs_i = vx[bi, :n_v].tolist()
                ys_i = vy[bi, :n_v].tolist()
                pts = list(zip(xs_i, ys_i))
                geom6[bi] = torch.tensor(
                    [
                        sum(xs_i) / (n_v * 100.0) - 1.0,
                        sum(ys_i) / (n_v * 100.0) - 1.0,
                        min(xs_i) / 100.0 - 1.0,
                        min(ys_i) / 100.0 - 1.0,
                        max(xs_i) / 100.0 - 1.0,
                        max(ys_i) / 100.0 - 1.0,
                    ],
                    device=device,
                )
                out_records[bi].append(
                    {
                        "prim": p_i,
                        "layer": int(layer[bi].item()),
                        "dir_idx": int(dir_idx[bi].item()),
                        "color0": int(c0[bi].item()),
                        "color1": int(c1[bi].item()),
                        "soft_idx": int(soft[bi].item()),
                        "weight_idx": int(weight[bi].item()),
                        "opac_idx": int(opac[bi].item()),
                        "has_pressure": int(has_p[bi].item()),
                        "press_mag_idx": int(p_mag[bi].item()),
                        "anchor_x": int(ax[bi].item()),
                        "anchor_y": int(ay[bi].item()),
                        "n_verts": n_v,
                        "verts_xy": pts,
                    }
                )
            if all(finished):
                break
            cur_emb = (cond_attr + self.prev_geom_proj(geom6.to(dtype))).unsqueeze(1)

        return out_records
