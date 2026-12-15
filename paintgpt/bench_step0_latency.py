"""
Step 0 — Warm Batch-1 CPU (<30s budget) & GPU (<=3s budget) Latency Micro-Benchmark.

Benchmarks the full standalone PaintGPT pipeline components at exact target parameter counts:
  1. Text Encoder T (~13.8M, 6L d=384 d_ff=1024, 8k BPE)
  2. Stage-1 Visual Planner P (~65M, 12L d=576 d_ff=1536, shared adaLN-Zero DiT, 16 & 20 flow steps)
  3. Autoencoder Decoder A.dec (~8.0M, 32x32x8 -> 256x256)
  4. Stage-2 Painter V — Primary: Stroke-Level Conditional AR (~45M, 8L d=512 + PixelFPNStem 9ch
     + conditional local vertex-slot decoder with self-attention across vertex slots, 320 steps)
  5. Stage-2 Painter V — Control: Optimized Scalar-Token AR (~43M, 8L d=512 + PixelFPNStem 9ch,
     static KV cache + LUT grammar FSM + optional torch.compile, tested at 3,200 & uncapped p95 tokens)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.model import PixelFPNStem, RMSNorm, apply_rope, build_rope_cache  # noqa: E402
from paintgpt.stroke_codec import build_grammar_lut  # noqa: E402
from paintgpt.tokenizer import VOCAB_SIZE  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---- 1. Text Encoder T (~13.8M, 6L d=384 d_ff=1024, 8k BPE) ----
class SwiGLUMLP(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TextEncoderBlock(nn.Module):
    def __init__(self, d_model=384, n_heads=6, d_ff=1024):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ff = SwiGLUMLP(d_model, d_ff)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        return x + self.ff(self.norm2(x))


class BenchTextEncoder(nn.Module):
    def __init__(self, vocab=8192, d_model=384, n_layers=6, n_heads=6, d_ff=1024, max_len=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([TextEncoderBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, ids):
        x = self.tok(ids) + self.pos[:, : ids.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


# ---- 2. Stage-1 Planner P (~65M, 12L d=576 d_ff=1536, shared adaLN-Zero DiT) ----
class DiTBlockSharedAdaLN(nn.Module):
    def __init__(self, d_model=576, n_heads=9, d_ff=1536):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ckv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cproj = nn.Linear(d_model, d_model, bias=False)
        self.norm3 = RMSNorm(d_model)
        self.ff = SwiGLUMLP(d_model, d_ff)
        self.scale_shift_table = nn.Parameter(torch.zeros(6, d_model))

    def forward(self, x, ctx, t_mod):
        B, T, C = x.shape
        s1, sh1, g1, s2, sh2, g2 = (self.scale_shift_table.unsqueeze(0) + t_mod).chunk(6, dim=1)
        h = self.norm1(x) * (1 + s1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + g1 * self.proj(y)

        # Cross-attn to text
        S = ctx.shape[1]
        q2 = self.cq(self.norm2(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k2, v2 = self.ckv(ctx).chunk(2, dim=-1)
        k2 = k2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v2 = v2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        y2 = F.scaled_dot_product_attention(q2, k2, v2).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.cproj(y2)

        h3 = self.norm3(x) * (1 + s2) + sh2
        return x + g2 * self.ff(h3)


class BenchPlannerDiT(nn.Module):
    def __init__(self, in_ch=8, patch=2, d_model=576, n_layers=12, n_heads=9, d_ff=1536, text_dim=384):
        super().__init__()
        self.patch = patch
        self.in_proj = nn.Conv2d(in_ch, d_model, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, (32 // patch) ** 2, d_model) * 0.02)
        self.txt_proj = nn.Linear(text_dim, d_model, bias=False)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        self.blocks = nn.ModuleList([DiTBlockSharedAdaLN(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, patch * patch * in_ch)

    def forward(self, z, t_emb, txt):
        B, C, H, W = z.shape
        x = self.in_proj(z).flatten(2).transpose(1, 2) + self.pos
        ctx = self.txt_proj(txt)
        t_mod = self.t_mlp(t_emb).view(B, 6, -1)
        for blk in self.blocks:
            x = blk(x, ctx, t_mod)
        y = self.out_proj(self.norm_f(x))
        p = self.patch
        gh, gw = H // p, W // p
        return y.view(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H, W)


# ---- 3. Autoencoder Decoder A.dec (~8.0M, 32x32x8 -> 256x256x3) ----
class ResBlock2d(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(16, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(16, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class BenchAEDecoder(nn.Module):
    def __init__(self, latent_ch=8):
        super().__init__()
        self.in_conv = nn.Conv2d(latent_ch, 256, 3, padding=1)
        self.s1 = nn.Sequential(ResBlock2d(256), ResBlock2d(256))
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(256, 192, 3, padding=1), ResBlock2d(192), ResBlock2d(192))
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(192, 128, 3, padding=1), ResBlock2d(128), ResBlock2d(128))
        self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(128, 64, 3, padding=1), ResBlock2d(64))
        self.out = nn.Sequential(nn.GroupNorm(16, 64), nn.SiLU(), nn.Conv2d(64, 3, 3, padding=1))

    def forward(self, z):
        x = self.s1(self.in_conv(z))
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        return self.out(x)


# ---- Shared Static-KV-Cache Block for both V_scalar and V_stroke ----
class StaticKVBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=1368):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.cq = nn.Linear(d_model, d_model, bias=False)
        self.ckv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cproj = nn.Linear(d_model, d_model, bias=False)
        self.norm3 = RMSNorm(d_model)
        self.ff = SwiGLUMLP(d_model, d_ff)

    def precompute_ctx_kv(self, ctx):
        B, S, _ = ctx.shape
        k, v = self.ckv(ctx).chunk(2, dim=-1)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        return k, v

    def decode_step(self, x, cos, sin, k_cache, v_cache, pos, ctx_k, ctx_v):
        B, _, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_rope(q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_cache[:, :, pos : pos + 1, :] = k
        v_cache[:, :, pos : pos + 1, :] = v
        y = F.scaled_dot_product_attention(q, k_cache[:, :, : pos + 1, :], v_cache[:, :, : pos + 1, :])
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, 1, C))

        q2 = self.cq(self.norm2(x)).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        y2 = F.scaled_dot_product_attention(q2, ctx_k, ctx_v)
        x = x + self.cproj(y2.transpose(1, 2).contiguous().view(B, 1, C))
        return x + self.ff(self.norm3(x))


# ---- 4. Stage-2 V_scalar (~42.7M, 8L d=512 + PixelFPNStem 9ch + Static KV + LUT FSM) ----
class BenchScalarPainter(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=8, d_ff=1368, max_len=4096):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.fpn = PixelFPNStem(in_ch=9, d_model=d_model, grid=32)
        self.img_pos = nn.Parameter(torch.randn(1, 1024, d_model) * 0.02)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([StaticKVBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        allowed_mask, next_state, start_state, _ = build_grammar_lut()
        self.register_buffer("fsm_mask", torch.from_numpy(allowed_mask))
        self.register_buffer("fsm_next", torch.from_numpy(next_state).long())
        self.start_state = int(start_state)

    def decode_step_fn(self, tok, pos, fsm_state, cos, sin, k_caches, v_caches, ctx_ks, ctx_vs):
        x = self.tok_emb(tok)
        for i, blk in enumerate(self.blocks):
            x = blk.decode_step(x, cos, sin, k_caches[i], v_caches[i], pos, ctx_ks[i], ctx_vs[i])
        logits = self.lm_head(self.norm_f(x)).squeeze(1)
        mask = self.fsm_mask[fsm_state]
        logits = logits.masked_fill(~mask, -1e4)
        nxt_tok = logits.argmax(dim=-1, keepdim=True)
        nxt_state = self.fsm_next[fsm_state, nxt_tok.squeeze(1)]
        return nxt_tok, nxt_state

    @torch.inference_mode()
    def run_decode(self, pix_9ch, n_tokens, use_compile=False):
        device = pix_9ch.device
        dtype = pix_9ch.dtype
        ctx = self.fpn(pix_9ch) + self.img_pos.to(dtype)
        ctx_ks, ctx_vs = [], []
        for blk in self.blocks:
            ck, cv = blk.precompute_ctx_kv(ctx)
            ctx_ks.append(ck)
            ctx_vs.append(cv)

        k_caches = [torch.empty((1, self.n_heads, n_tokens, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((1, self.n_heads, n_tokens, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        cos_all, sin_all = build_rope_cache(n_tokens, self.head_dim, device)

        step_fn = self.decode_step_fn
        if use_compile:
            step_fn = torch.compile(step_fn, fullgraph=False)

        tok = torch.ones((1, 1), dtype=torch.long, device=device)
        fsm_state = torch.full((1,), self.start_state, dtype=torch.long, device=device)
        for pos in range(n_tokens):
            tok, fsm_state = step_fn(
                tok, pos, fsm_state, cos_all[pos : pos + 1], sin_all[pos : pos + 1],
                k_caches, v_caches, ctx_ks, ctx_vs,
            )
        return tok


# ---- 5. Stage-2 V_stroke (~45M, 8L d=512 + PixelFPNStem 9ch + Conditional Local Vertex-Slot Decoder) ----
class LocalVertexSlotDecoder(nn.Module):
    """
    2-layer Transformer over 24 vertex slots (self-attention across vertex slots) conditioned on
    the global stroke hidden state + sampled attributes (prim, layer, color, anchor, n_verts).
    """

    def __init__(self, d_global=512, d_local=256, n_heads=4, max_verts=24):
        super().__init__()
        self.max_verts = max_verts
        self.cond_proj = nn.Linear(d_global, d_local, bias=False)
        self.slot_emb = nn.Parameter(torch.randn(1, max_verts, d_local) * 0.02)
        self.blocks = nn.ModuleList([TextEncoderBlock(d_local, n_heads, d_local * 2) for _ in range(2)])
        self.norm = RMSNorm(d_local)
        self.head_x = nn.Linear(d_local, 201)
        self.head_y = nn.Linear(d_local, 201)

    def forward(self, h_cond):
        # h_cond: (B, d_global)
        x = self.slot_emb.to(h_cond.dtype) + self.cond_proj(h_cond).unsqueeze(1)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        return self.head_x(x), self.head_y(x)


class BenchStrokePainter(nn.Module):
    def __init__(self, d_model=512, n_layers=8, n_heads=8, d_ff=1368, max_strokes=320):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.fpn = PixelFPNStem(in_ch=9, d_model=d_model, grid=32)
        self.img_pos = nn.Parameter(torch.randn(1, 1024, d_model) * 0.02)

        # Previous-stroke summary embedding (prim + layer + color0 + anchor + n_verts + vert summary)
        self.prim_emb = nn.Embedding(4, d_model)
        self.layer_emb = nn.Embedding(3, d_model)
        self.c0_emb = nn.Embedding(4096, d_model)
        self.ax_emb = nn.Embedding(201, d_model)
        self.ay_emb = nn.Embedding(201, d_model)
        self.nv_emb = nn.Embedding(25, d_model)

        self.blocks = nn.ModuleList([StaticKVBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)

        # Global stroke heads (separate pressure-presence & magnitude)
        self.head_prim = nn.Linear(d_model, 4)
        self.head_layer = nn.Linear(d_model, 3)
        self.head_dir = nn.Linear(d_model, 5)
        self.head_c0 = nn.Linear(d_model, 4096)
        self.head_c1 = nn.Linear(d_model, 4096)
        self.head_soft = nn.Linear(d_model, 5)
        self.head_weight = nn.Linear(d_model, 4)
        self.head_opac = nn.Linear(d_model, 8)
        self.head_has_press = nn.Linear(d_model, 2)
        self.head_press_mag = nn.Linear(d_model, 6)
        self.head_ax = nn.Linear(d_model, 201)
        self.head_ay = nn.Linear(d_model, 201)
        self.head_nv = nn.Linear(d_model, 25)

        self.vertex_decoder = LocalVertexSlotDecoder(d_global=d_model, d_local=256, n_heads=4, max_verts=24)

    @torch.inference_mode()
    def run_decode(self, pix_9ch, n_strokes=320):
        device = pix_9ch.device
        dtype = pix_9ch.dtype
        ctx = self.fpn(pix_9ch) + self.img_pos.to(dtype)
        ctx_ks, ctx_vs = [], []
        for blk in self.blocks:
            ck, cv = blk.precompute_ctx_kv(ctx)
            ctx_ks.append(ck)
            ctx_vs.append(cv)

        k_caches = [torch.empty((1, self.n_heads, n_strokes, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        v_caches = [torch.empty((1, self.n_heads, n_strokes, self.head_dim), device=device, dtype=dtype) for _ in range(self.n_layers)]
        cos_all, sin_all = build_rope_cache(n_strokes, self.head_dim, device)

        prim = torch.zeros((1,), dtype=torch.long, device=device)
        layer = torch.zeros((1,), dtype=torch.long, device=device)
        c0 = torch.zeros((1,), dtype=torch.long, device=device)
        ax = torch.zeros((1,), dtype=torch.long, device=device)
        ay = torch.zeros((1,), dtype=torch.long, device=device)
        nv = torch.full((1,), 4, dtype=torch.long, device=device)

        for pos in range(n_strokes):
            x = (self.prim_emb(prim) + self.layer_emb(layer) + self.c0_emb(c0) + self.ax_emb(ax) + self.ay_emb(ay) + self.nv_emb(nv)).unsqueeze(1)
            for i, blk in enumerate(self.blocks):
                x = blk.decode_step(x, cos_all[pos : pos + 1], sin_all[pos : pos + 1], k_caches[i], v_caches[i], pos, ctx_ks[i], ctx_vs[i])
            h = self.norm_f(x).squeeze(1)
            prim = self.head_prim(h).argmax(dim=-1)
            layer = self.head_layer(h).argmax(dim=-1)
            c0 = self.head_c0(h).argmax(dim=-1)
            _ = self.head_c1(h).argmax(dim=-1)
            _ = self.head_has_press(h).argmax(dim=-1)
            _ = self.head_press_mag(h).argmax(dim=-1)
            ax = self.head_ax(h).argmax(dim=-1)
            ay = self.head_ay(h).argmax(dim=-1)
            nv = self.head_nv(h).argmax(dim=-1)
            h_cond = h + self.prim_emb(prim) + self.layer_emb(layer) + self.c0_emb(c0) + self.ax_emb(ax) + self.ay_emb(ay) + self.nv_emb(nv)
            vx, vy = self.vertex_decoder(h_cond)
            _ = vx.argmax(dim=-1), vy.argmax(dim=-1)
        return prim


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def bench_device(device_str, dtype, p95_tokens=5200, try_compile=False):
    device = torch.device(device_str)
    print(f"\n--- Benchmarking on {device_str} (dtype={dtype}, compile={try_compile}) ---", flush=True)

    T_mod = BenchTextEncoder().to(device=device, dtype=dtype).eval()
    P_mod = BenchPlannerDiT().to(device=device, dtype=dtype).eval()
    A_mod = BenchAEDecoder().to(device=device, dtype=dtype).eval()
    V_stroke = BenchStrokePainter().to(device=device, dtype=dtype).eval()
    V_scalar = BenchScalarPainter().to(device=device, dtype=dtype).eval()

    params = {
        "T_M": round(count_params(T_mod) / 1e6, 2),
        "P_M": round(count_params(P_mod) / 1e6, 2),
        "A_dec_M": round(count_params(A_mod) / 1e6, 2),
        "V_stroke_M": round(count_params(V_stroke) / 1e6, 2),
        "V_scalar_M": round(count_params(V_scalar) / 1e6, 2),
    }
    params["total_stroke_pipeline_M"] = round(params["T_M"] + params["P_M"] + params["A_dec_M"] + params["V_stroke_M"], 2)
    params["total_scalar_pipeline_M"] = round(params["T_M"] + params["P_M"] + params["A_dec_M"] + params["V_scalar_M"], 2)
    print(f"Param counts (M): {params}", flush=True)

    ids = torch.randint(0, 8192, (1, 64), device=device)
    z = torch.randn((1, 8, 32, 32), device=device, dtype=dtype)
    t_emb = torch.randn((1, 576), device=device, dtype=dtype)
    pix9 = torch.randn((1, 9, 256, 256), device=device, dtype=dtype)

    res = {"device": device_str, "dtype": str(dtype), "params_M": params}

    with torch.inference_mode():
        # Warmup + time T
        txt = T_mod(ids)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(5):
            txt = T_mod(ids)
        sync(device)
        res["T_ms"] = round((time.perf_counter() - t0) * 1000.0 / 5.0, 2)

        # Warmup + time P (16 & 20 steps)
        _ = P_mod(z, t_emb, txt)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(16):
            z = P_mod(z, t_emb, txt)
        sync(device)
        p16_s = time.perf_counter() - t0
        res["P_16steps_s"] = round(p16_s, 3)
        res["P_20steps_s"] = round(p16_s * (20.0 / 16.0), 3)

        # Warmup + time A.dec
        _ = A_mod(z)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(3):
            _ = A_mod(z)
        sync(device)
        res["A_dec_ms"] = round((time.perf_counter() - t0) * 1000.0 / 3.0, 2)

        # Warmup + time V_stroke (320 steps)
        _ = V_stroke.run_decode(pix9, n_strokes=16)
        sync(device)
        t0 = time.perf_counter()
        _ = V_stroke.run_decode(pix9, n_strokes=320)
        sync(device)
        res["V_stroke_320_s"] = round(time.perf_counter() - t0, 3)

        # Warmup + time V_scalar (balanced 3,200 tokens)
        _ = V_scalar.run_decode(pix9, n_tokens=32, use_compile=False)
        sync(device)
        t0 = time.perf_counter()
        _ = V_scalar.run_decode(pix9, n_tokens=3200, use_compile=False)
        sync(device)
        res["V_scalar_3200_eager_s"] = round(time.perf_counter() - t0, 3)

        # Time V_scalar at uncapped p95 tokens (measure 1000 tokens if CPU is slow, else full)
        if device.type == "cpu" and res["V_scalar_3200_eager_s"] > 20.0:
            res[f"V_scalar_{p95_tokens}_eager_s_est"] = round(res["V_scalar_3200_eager_s"] * (p95_tokens / 3200.0), 3)
        else:
            t0 = time.perf_counter()
            _ = V_scalar.run_decode(pix9, n_tokens=p95_tokens, use_compile=False)
            sync(device)
            res[f"V_scalar_{p95_tokens}_eager_s"] = round(time.perf_counter() - t0, 3)

        if try_compile and device.type == "cuda":
            try:
                _ = V_scalar.run_decode(pix9, n_tokens=64, use_compile=True)
                sync(device)
                t0 = time.perf_counter()
                _ = V_scalar.run_decode(pix9, n_tokens=3200, use_compile=True)
                sync(device)
                res["V_scalar_3200_compiled_s"] = round(time.perf_counter() - t0, 3)
            except Exception as e:
                res["V_scalar_compile_error"] = str(e)

    base_s = res["T_ms"] / 1000.0 + res["P_20steps_s"] + res["A_dec_ms"] / 1000.0
    res["e2e_stroke_320_s"] = round(base_s + res["V_stroke_320_s"], 3)
    res["e2e_scalar_3200_eager_s"] = round(base_s + res["V_scalar_3200_eager_s"], 3)
    if "V_scalar_3200_compiled_s" in res:
        res["e2e_scalar_3200_compiled_s"] = round(base_s + res["V_scalar_3200_compiled_s"], 3)

    print(json.dumps(res, indent=2), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-report", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--cpu-threads", type=int, default=8)
    args = ap.parse_args()

    p95_tokens = 5200
    if args.audit_report and Path(args.audit_report).exists():
        rep = json.loads(Path(args.audit_report).read_text())
        p95_d = rep.get("regime_distributions", {}).get("dense_s12", {}).get("v3_full_tokens", {}).get("p95")
        if p95_d:
            p95_tokens = int(round(float(p95_d)))
    print(f"Using dense_s12 uncapped p95 token count = {p95_tokens}", flush=True)

    results = {"p95_tokens": p95_tokens, "cpu_threads": args.cpu_threads}

    torch.set_num_threads(args.cpu_threads)
    results["cpu_fp32"] = bench_device("cpu", torch.float32, p95_tokens=p95_tokens, try_compile=False)
    results["cpu_bf16"] = bench_device("cpu", torch.bfloat16, p95_tokens=p95_tokens, try_compile=False)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        results["gpu_name"] = gpu_name
        gpu_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        results["gpu"] = bench_device("cuda", gpu_dtype, p95_tokens=p95_tokens, try_compile=True)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"Saved latency benchmark to {out_p}", flush=True)


if __name__ == "__main__":
    main()
