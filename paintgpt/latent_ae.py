"""
Standalone From-Scratch Continuous Latent Autoencoder (256x256 -> 32x32xC, C=8 or 16)
for PaintGPT Stage-1 Visual Planner.

Zero pretrained weights (no pretrained VAE, no pretrained LPIPS/VGG).
Inference uses ONLY `decoder` (~8.2M params); `encoder` is training-only.
Preserves small focal objects/details via:
  - Pixel L1 + L2 loss
  - Multi-scale Sobel/Laplacian high-frequency edge loss (1x, 2x, 4x scales)
  - Tiny KL regularization (beta ~ 1e-6) for smooth, unit-scale Rectified-Flow latents
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LatentAEConfig:
    in_ch: int = 3
    latent_ch: int = 8       # 8 (primary) or 16 (ablation)
    base_ch: int = 64
    ch_mults: tuple = (1, 2, 3, 4)  # 64, 128, 192, 256 -> A.dec ~8.2M params
    num_res_blocks: int = 2
    kl_weight: float = 1e-6


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch=None):
        super().__init__()
        out_ch = out_ch or in_ch
        g1 = min(16, in_ch)
        g2 = min(16, out_ch)
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class MidAttnBlock(nn.Module):
    """Lightweight 2D self-attention at 32x32 bottleneck (1024 tokens) for global color/detail consistency."""

    def __init__(self, ch, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = ch // n_heads
        self.norm = nn.GroupNorm(16, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1, bias=False)
        self.proj = nn.Conv2d(ch, ch, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q = q.view(B, self.n_heads, self.head_dim, H * W).transpose(2, 3)
        k = k.view(B, self.n_heads, self.head_dim, H * W).transpose(2, 3)
        v = v.view(B, self.n_heads, self.head_dim, H * W).transpose(2, 3)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(2, 3).contiguous().view(B, C, H, W)
        return x + self.proj(y)


class LatentEncoder(nn.Module):
    """256x256x3 -> 32x32x(2*latent_ch) (mean, logvar). Training-only."""

    def __init__(self, cfg: LatentAEConfig):
        super().__init__()
        chs = [cfg.base_ch * m for m in cfg.ch_mults]  # [64, 128, 192, 256]
        self.in_conv = nn.Conv2d(cfg.in_ch, chs[0], 3, padding=1)
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(len(chs)):
            blocks = [ResBlock(chs[i], chs[i]) for _ in range(cfg.num_res_blocks)]
            self.stages.append(nn.Sequential(*blocks))
            if i < len(chs) - 1:
                self.downs.append(nn.Conv2d(chs[i], chs[i + 1], 3, stride=2, padding=1))
        self.mid = nn.Sequential(ResBlock(chs[-1]), MidAttnBlock(chs[-1]), ResBlock(chs[-1]))
        self.out_norm = nn.GroupNorm(16, chs[-1])
        self.out_conv = nn.Conv2d(chs[-1], 2 * cfg.latent_ch, 3, padding=1)

    def forward(self, x):
        h = self.in_conv(x)
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < len(self.downs):
                h = self.downs[i](h)
        h = self.mid(h)
        h = self.out_conv(F.silu(self.out_norm(h)))
        mean, logvar = h.chunk(2, dim=1)
        logvar = logvar.clamp(-20.0, 4.0)
        return mean, logvar


class LatentDecoder(nn.Module):
    """32x32xlatent_ch -> 256x256x3. Deployed at inference (~8.2M params)."""

    def __init__(self, cfg: LatentAEConfig):
        super().__init__()
        chs = [cfg.base_ch * m for m in reversed(cfg.ch_mults)]  # [256, 192, 128, 64]
        self.in_conv = nn.Conv2d(cfg.latent_ch, chs[0], 3, padding=1)
        self.mid = nn.Sequential(ResBlock(chs[0]), MidAttnBlock(chs[0]), ResBlock(chs[0]))
        self.stages = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in range(len(chs)):
            n_b = cfg.num_res_blocks if i < len(chs) - 1 else 1
            blocks = [ResBlock(chs[i], chs[i]) for _ in range(n_b)]
            self.stages.append(nn.Sequential(*blocks))
            if i < len(chs) - 1:
                self.ups.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"),
                        nn.Conv2d(chs[i], chs[i + 1], 3, padding=1),
                    )
                )
        self.out_norm = nn.GroupNorm(16, chs[-1])
        self.out_conv = nn.Conv2d(chs[-1], cfg.in_ch, 3, padding=1)

    def forward(self, z):
        h = self.mid(self.in_conv(z))
        for i, stage in enumerate(self.stages):
            h = stage(h)
            if i < len(self.ups):
                h = self.ups[i](h)
        return torch.tanh(self.out_conv(F.silu(self.out_norm(h))))


class LatentAE(nn.Module):
    def __init__(self, cfg: LatentAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = LatentEncoder(cfg)
        self.decoder = LatentDecoder(cfg)

    def encode(self, x, sample=True):
        mean, logvar = self.encoder(x)
        if sample and self.training:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample=True):
        z, mean, logvar = self.encode(x, sample=sample)
        recon = self.decode(z)
        return recon, mean, logvar


class MultiScaleEdgeLoss(nn.Module):
    """
    Zero-pretrained high-frequency detail preservation loss:
    Multi-scale Sobel gradient + Laplacian L1 loss at 1x, 2x, 4x resolutions.
    """

    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        sy = sx.t()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        k = torch.stack([sx, sy, lap], dim=0).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("kernels", k.repeat(3, 1, 1, 1))  # (9, 1, 3, 3) for groups=3

    def _edges(self, x):
        # Depthwise apply 3 filters per RGB channel -> (B, 9, H, W)
        return F.conv2d(x, self.kernels.to(x.dtype), padding=1, groups=3)

    def forward(self, pred, target):
        loss = 0.0
        p, t = pred, target
        for w in (1.0, 0.5, 0.25):
            loss = loss + w * F.l1_loss(self._edges(p), self._edges(t))
            p = F.avg_pool2d(p, 2)
            t = F.avg_pool2d(t, 2)
        return loss


def ae_loss(recon, target, mean, logvar, edge_fn, kl_weight=1e-6):
    # Inputs in [-1, 1]
    l_l1 = F.l1_loss(recon, target)
    l_mse = F.mse_loss(recon, target)
    l_edge = edge_fn(recon, target)
    kl = -0.5 * torch.mean(1.0 + logvar - mean.pow(2) - logvar.exp())
    total = l_l1 + 0.5 * l_mse + 0.35 * l_edge + kl_weight * kl
    return total, {"l1": l_l1.item(), "mse": l_mse.item(), "edge": l_edge.item(), "kl": kl.item()}
