"""
Stage-1 Visual Planner P (~65M, 12L d=576 d_ff=1536, shared adaLN-Zero Rectified-Flow DiT)
generating 32x32xC continuous painting latents (decoded by A.dec to 256x256) in 16-20 flow steps.

Zero pretrained weights. Conditioned on standalone TextEncoder T (6L d=384, 8k BPE).
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from paintgpt.model import RMSNorm


@dataclass
class PlannerDiTConfig:
    latent_ch: int = 8          # 8 or 16 (matched to winning AE)
    latent_size: int = 32       # 32x32 latent grid
    patch_size: int = 2         # 16x16 = 256 tokens
    d_model: int = 576
    n_layers: int = 12
    n_heads: int = 9            # head_dim = 64
    d_ff: int = 1536
    text_dim: int = 384
    dropout: float = 0.0


def build_2d_sincos_pos(grid_h, grid_w, dim, device):
    assert dim % 4 == 0
    d4 = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(d4, device=device, dtype=torch.float32) / d4))
    y = torch.arange(grid_h, device=device, dtype=torch.float32)
    x = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = torch.outer(yy.reshape(-1), omega)
    out_x = torch.outer(xx.reshape(-1), omega)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return pos.unsqueeze(0)  # (1, H*W, dim)


def sinusoidal_timestep_embedding(t, dim):
    # t: (B,) in [0, 1]
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class SharedAdaLNDiTBlock(nn.Module):
    """PixArt-style shared adaLN-Zero DiT block with cross-attention to text sequence."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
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
        self.ff = SwiGLUMLP(d_model, d_ff, dropout=dropout)

        # Per-block lightweight modulation bias (6 x d_model) added to shared t+pooled_text modulation
        self.scale_shift_table = nn.Parameter(torch.zeros(6, d_model))
        self.dropout = dropout

    def forward(self, x, txt_ctx, txt_mask, t_mod):
        B, T, C = x.shape
        s1, sh1, g1, s2, sh2, g2 = (self.scale_shift_table.unsqueeze(0) + t_mod).chunk(6, dim=1)

        # Self-attention
        h = self.norm1(x) * (1.0 + s1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + g1 * self.proj(y.transpose(1, 2).contiguous().view(B, T, C))

        # Cross-attention to text tokens
        S = txt_ctx.shape[1]
        q2 = self.cq(self.norm2(x)).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k2, v2 = self.ckv(txt_ctx).chunk(2, dim=-1)
        k2 = k2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v2 = v2.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = txt_mask[:, None, None, :] if txt_mask is not None else None
        y2 = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.cproj(y2.transpose(1, 2).contiguous().view(B, T, C))

        # Feed-forward
        h3 = self.norm3(x) * (1.0 + s2) + sh2
        return x + g2 * self.ff(h3)


class PlannerDiT(nn.Module):
    """~65M Rectified-Flow DiT Visual Planner."""

    def __init__(self, cfg: PlannerDiTConfig):
        super().__init__()
        self.cfg = cfg
        g = cfg.latent_size // cfg.patch_size
        self.grid = g
        self.in_proj = nn.Conv2d(cfg.latent_ch, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.register_buffer("pos_emb", build_2d_sincos_pos(g, g, cfg.d_model, torch.device("cpu")), persistent=False)

        self.txt_seq_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model, bias=False),
            RMSNorm(cfg.d_model),
        )
        self.txt_pool_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.t_embedder = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.shared_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.d_model, 6 * cfg.d_model),
        )

        self.blocks = nn.ModuleList(
            [SharedAdaLNDiTBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 2 * cfg.d_model))
        self.out_proj = nn.Linear(cfg.d_model, cfg.patch_size * cfg.patch_size * cfg.latent_ch)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init output projection & adaLN gates for stable Rectified-Flow start
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.shared_adaln[-1].weight)
        nn.init.zeros_(self.shared_adaln[-1].bias)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)

    def forward(self, z_t, t, txt_seq, txt_pooled, txt_mask=None):
        """
        z_t: (B, C, 32, 32) noisy latent at flow time t in [0, 1]
        t:   (B,) float32 in [0, 1] (0 = pure noise, 1 = clean data)
        txt_seq:    (B, S, text_dim)
        txt_pooled: (B, text_dim)
        """
        B, C, H, W = z_t.shape
        x = self.in_proj(z_t).flatten(2).transpose(1, 2) + self.pos_emb.to(z_t.dtype)
        ctx = self.txt_seq_proj(txt_seq.to(z_t.dtype))

        cond = self.t_embedder(sinusoidal_timestep_embedding(t, self.cfg.d_model).to(z_t.dtype))
        cond = cond + self.txt_pool_proj(txt_pooled.to(z_t.dtype))
        t_mod = self.shared_adaln(cond).view(B, 6, self.cfg.d_model)

        for blk in self.blocks:
            x = blk(x, ctx, txt_mask, t_mod)

        s_f, sh_f = self.final_adaln(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.norm_f(x) * (1.0 + s_f) + sh_f
        y = self.out_proj(x)
        p = self.cfg.patch_size
        gh, gw = H // p, W // p
        return y.view(B, gh, gw, C, p, p).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H, W)

    @torch.inference_mode()
    def sample_euler(
        self,
        txt_seq,
        txt_pooled,
        txt_mask,
        uncond_seq=None,
        uncond_pooled=None,
        uncond_mask=None,
        steps=20,
        cfg_scale=4.5,
        generator=None,
    ):
        """Fast Rectified-Flow Euler ODE sampler (t: 0 -> 1)."""
        device = txt_seq.device
        dtype = txt_seq.dtype
        B = txt_seq.shape[0]
        z = torch.randn(
            (B, self.cfg.latent_ch, self.cfg.latent_size, self.cfg.latent_size),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        use_cfg = (uncond_seq is not None and cfg_scale > 1.0)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)

        for i in range(steps):
            t_cur = ts[i]
            dt = ts[i + 1] - ts[i]
            t_vec = torch.full((B,), float(t_cur.item()), device=device, dtype=torch.float32)
            if use_cfg:
                z_in = torch.cat([z, z], dim=0).to(dtype)
                t_in = torch.cat([t_vec, t_vec], dim=0)
                seq_in = torch.cat([txt_seq, uncond_seq], dim=0)
                pool_in = torch.cat([txt_pooled, uncond_pooled], dim=0)
                mask_in = torch.cat([txt_mask, uncond_mask], dim=0) if txt_mask is not None else None
                v_all = self.forward(z_in, t_in, seq_in, pool_in, mask_in).float()
                v_c, v_u = v_all[:B], v_all[B:]
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = self.forward(z.to(dtype), t_vec, txt_seq, txt_pooled, txt_mask).float()
            z = z + dt * v
        return z
