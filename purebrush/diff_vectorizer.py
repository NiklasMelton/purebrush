"""
PureBrush Stage-2 Differentiable Pure-Brushstroke Vectorizer (0 Neural Params, CUDA / Apple MPS / CPU).

Paints purely with 4 coarse-to-fine differentiable Catmull-Rom brushstroke stages matching
renderer/drawing.js (version: 1) semantics (zero jagged k-means polygon slabs!):
  - Layer 0: Horizon gradient split + 100 broad soft washes (weights {7, 20}, feathered softness)
  - Layer 1: 180 mid soft-blended brushwork strokes (weights {3, 7}, semi-transparent glazing)
  - Layer 2A: 240 fine feathered brushwork strokes (weights {1, 3}) @ 192x192
  - Layer 2B: 380 ultra-fine tiny-dab focal liner strokes (weight=1, span=0.35..1.8, learned
              pressure in [0.08, 0.93] matching drawing.js radius = weight*(0.2+0.8*p)/2) @ 256x256

Zero neural weights, 100% native drawing.js (version: 1) JSON output, focal-weighted L1 +
multi-scale Sobel edge loss.
"""
from dataclasses import dataclass
import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from purebrush.diff_raster_cpu import is_available as _cpu_raster_available, render_strokes_diff_cpu
from purebrush.plan_vectorizer import (
    compute_focal_weight,
    compute_pseudo_depth,
    fit_layer0_background,
    rasterize_stroke_inplace,
    rgb_to_hex,
)

DISCRETE_WEIGHTS = [1.0, 3.0, 7.0, 20.0]
SOFT_MAX = {"broad": 0.90, "mid": 0.65, "fine": 0.45, "micro": 0.0}


def _clamp_chroma_tensor(cols: torch.Tensor, chroma_cap: float) -> torch.Tensor:
    if chroma_cap >= 0.20:
        return cols
    c_max = cols.max(dim=-1, keepdim=True).values
    c_min = cols.min(dim=-1, keepdim=True).values
    chroma = (c_max - c_min).clamp_min(1e-6)
    luma = cols.mean(dim=-1, keepdim=True)
    scale = (chroma_cap / chroma).clamp(max=1.0)
    return (luma + (cols - luma) * scale).clamp(0.0, 1.0)


@dataclass
class DiffVectorizerConfig:
    n_broad: int = 100
    broad_steps: int = 50
    n_mid: int = 180
    mid_steps: int = 55
    n_fine: int = 240
    fine_steps: int = 55
    n_micro: int = 380
    micro_steps: int = 65
    focal_boost: float = 1.8
    seed: int = 42


def _make_grid(res: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(0.5, 99.5, res, device=device)
    xs = torch.linspace(0.5, 99.5, res, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).view(res * res, 2)


_SOBEL_CACHE = {}


def _sobel_grads(img_hwc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (img_hwc.device, img_hwc.dtype)
    kernels = _SOBEL_CACHE.get(key)
    if kernels is None:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=img_hwc.dtype, device=img_hwc.device)
        ky = kx.transpose(-1, -2)
        kx = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        ky = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        kernels = (kx, ky)
        _SOBEL_CACHE[key] = kernels
    kx, ky = kernels
    x = img_hwc.permute(2, 0, 1).unsqueeze(0)
    return F.conv2d(x, kx, padding=1, groups=3), F.conv2d(x, ky, padding=1, groups=3)


def _catmull_rom_samples(ctrl_pts: torch.Tensor, steps_per_seg: int = 3) -> torch.Tensor:
    p0, p1, p2, p3 = ctrl_pts[:, 0], ctrl_pts[:, 1], ctrl_pts[:, 2], ctrl_pts[:, 3]
    knots = [p0, p1, p2, p3]
    ts = torch.linspace(0.0, 1.0, steps_per_seg + 1, device=ctrl_pts.device)[1:]
    out = [p0.unsqueeze(1)]
    for i in range(3):
        a = knots[i - 1] if i > 0 else knots[0]
        b = knots[i]
        c = knots[i + 1]
        d = knots[i + 2] if i + 2 < 4 else knots[3]
        len_bc = torch.linalg.norm(c - b, dim=-1, keepdim=True).clamp_min(1e-4)
        len_ba = torch.linalg.norm(b - a, dim=-1, keepdim=True)
        len_dc = torch.linalg.norm(d - c, dim=-1, keepdim=True)
        m = (c - a) * (len_bc / (len_bc + len_ba).clamp_min(1e-4))
        n = (d - b) * (len_bc / (len_bc + len_dc).clamp_min(1e-4))
        for t in ts:
            pt = b + t * (m + t * (3.0 * (c - b) - 2.0 * m - n + t * (2.0 * (b - c) + m + n)))
            out.append(pt.unsqueeze(1))
    return torch.cat(out, dim=1)


def _render_strokes_diff(
    grid_flat: torch.Tensor,
    H: int,
    W: int,
    ctrl_pts: torch.Tensor,
    colors: torch.Tensor,
    alphas: torch.Tensor,
    radii: torch.Tensor,
    softness: torch.Tensor,
    bg: torch.Tensor,
    use_pressure: bool = False,
    chunk: int = 16,
) -> torch.Tensor:
    N = ctrl_pts.shape[0]
    pts = _catmull_rom_samples(ctrl_pts, steps_per_seg=3)
    S = pts.shape[1]
    t = torch.linspace(0.0, 1.0, S, device=ctrl_pts.device).view(1, S)

    if use_pressure:
        r_eff = radii.unsqueeze(1).expand(N, S)
    else:
        seg_lens = torch.linalg.norm(pts[:, 1:] - pts[:, :-1], dim=-1)
        dists = torch.cat([torch.zeros(N, 1, device=pts.device, dtype=pts.dtype), torch.cumsum(seg_lens, dim=-1)], dim=-1)
        total_len = dists[:, -1:].clamp_min(1e-4)
        edge_len = torch.minimum(dists, total_len - dists)
        denom = torch.minimum(torch.full_like(total_len, 8.0), total_len / 3.0).clamp_min(1e-4)
        taper = 0.3 + 0.7 * (edge_len / denom).clamp(0.0, 1.0)
        # Match drawing.js: radius(1 * taper) = (weight / 2) * (0.2 + 0.8 * taper)
        r_eff = radii.unsqueeze(1) * (0.2 + 0.8 * taper)
    r_seg = 0.5 * (r_eff[:, :-1] + r_eff[:, 1:])

    a = pts[:, :-1, :]
    b = pts[:, 1:, :]

    # Fast exact tile-parallel C++17 path on CPU (100% mathematically equivalent)
    if ctrl_pts.device.type == "cpu" and _cpu_raster_available():
        return render_strokes_diff_cpu(a, b, r_seg, colors, alphas, softness, bg)

    ab = b - a
    ab2 = (ab * ab).sum(-1).clamp_min(1e-5)

    canvas = bg.view(H * W, 3).clone()
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        ac = a[s0:s1].unsqueeze(1)
        abc = ab[s0:s1].unsqueeze(1)
        ab2c = ab2[s0:s1].unsqueeze(1)
        rc = r_seg[s0:s1].unsqueeze(1).clamp_min(0.14)
        gf = grid_flat.unsqueeze(0).unsqueeze(2)

        proj = (((gf - ac) * abc).sum(-1) / ab2c).clamp(0.0, 1.0).unsqueeze(-1)
        dist = torch.linalg.norm(gf - (ac + proj * abc), dim=-1)
        min_rn = (dist / rc).min(dim=-1).values

        soft_c = softness[s0:s1].view(-1, 1)
        # Smooth sigmoid matched to drawing.js 16-layer spray cumulative alpha:
        # 50% contour at r_norm = 1 - 0.11*s, width = sqrt(0.16^2 + (1.2*s)^2), center_op = 1 - 0.55*s.
        r0 = 1.0 - 0.11 * soft_c
        hw = torch.sqrt(0.16 * 0.16 + (1.2 * soft_c).pow(2))
        sharp = 2.6 / hw
        cov = torch.sigmoid(sharp * (r0 - min_rn))
        center_op = 1.0 - 0.55 * soft_c
        a_maps = alphas[s0:s1].view(-1, 1) * center_op * cov

        for k in range(s1 - s0):
            ak = a_maps[k].unsqueeze(-1)
            canvas = canvas * (1.0 - ak) + colors[s0 + k].view(1, 3) * ak
    return canvas.view(H, W, 3)


def _init_stage_strokes(target_np, base_np, n_strokes, stage_name, device, seed, weight_map_np):
    H, W, _ = target_np.shape
    err = np.abs(target_np - base_np).mean(axis=-1)
    if weight_map_np is not None:
        err = err * weight_map_np
    gray_u8 = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gx_img = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy_img = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx_img * gx_img + gy_img * gy_img)
    edge_mag = edge_mag / max(1e-4, float(edge_mag.max()))

    edge_boost = (0.20 + 2.5 * edge_mag).astype(np.float32)
    rng = np.random.default_rng(seed)
    ctrls, cols, w_logits, softs, alps, press = [], [], [], [], [], []
    err_work = err.astype(np.float32, copy=True)

    # Precompute small local Gaussian suppression kernel per stage radius
    rad_map = {"broad": 9.0, "mid": 4.5, "fine": 2.4, "micro": 1.2}
    rad = rad_map[stage_name]
    r_win = int(math.ceil(3.5 * rad))
    ky_off, kx_off = np.ogrid[-r_win : r_win + 1, -r_win : r_win + 1]
    gauss_damp = (1.0 - 0.72 * np.exp(-(ky_off * ky_off + kx_off * kx_off) / (2.0 * rad * rad))).astype(np.float32)

    for idx_s in range(n_strokes):
        if stage_name in ("fine", "micro") and idx_s < int(0.65 * n_strokes):
            score_map = (err_work * edge_boost) ** 2
        else:
            score_map = err_work ** 2
        p = score_map.ravel()
        cdf = np.cumsum(p, dtype=np.float64)
        total = float(cdf[-1])
        if total < 1e-8:
            yi, xi = int(rng.integers(0, H)), int(rng.integers(0, W))
        else:
            idx = int(np.searchsorted(cdf, rng.random() * total, side="right"))
            if idx >= len(p):
                idx = len(p) - 1
            yi, xi = divmod(idx, W)

        x, y = (xi + 0.5) * 100.0 / W, (yi + 0.5) * 100.0 / H
        ang = math.atan2(float(gx_img[yi, xi]), -float(gy_img[yi, xi]))

        if stage_name == "broad":
            span = float(rng.uniform(12.0, 26.0))
            w_logits.append([-5.0, -3.0, 1.5, 1.0])  # {7, 20}
            softs.append(0.45)
            alps.append(0.68)
            press.append(1.0)
        elif stage_name == "mid":
            span = float(rng.uniform(4.5, 11.0))
            w_logits.append([-4.0, 1.5, 1.0, -5.0])  # {3, 7}
            softs.append(0.24)
            alps.append(0.72)
            press.append(1.0)
        elif stage_name == "fine":
            span = float(rng.uniform(1.8, 5.2))
            w_logits.append([1.5, 1.0, -5.0, -6.0])  # {1, 3}
            softs.append(0.10)
            alps.append(0.85)
            press.append(1.0)
        else:  # micro: ultra-short tiny dabs & crisp hairlines for 2-3px eyes, pupils, noses
            span = float(rng.uniform(0.35, 1.8))
            w_logits.append([4.0, -5.0, -6.0, -6.0])  # {1}
            softs.append(0.0)
            alps.append(0.95)
            press.append(0.25)

        dx, dy = math.cos(ang) * span * 0.5, math.sin(ang) * span * 0.5
        ctrls.append([
            [x - dx, y - dy],
            [x - dx * 0.33, y - dy * 0.33],
            [x + dx * 0.33, y + dy * 0.33],
            [x + dx, y + dy],
        ])
        cols.append(target_np[yi, xi])
        y0, y1 = max(0, yi - r_win), min(H, yi + r_win + 1)
        x0, x1 = max(0, xi - r_win), min(W, xi + r_win + 1)
        err_work[y0:y1, x0:x1] *= gauss_damp[y0 - yi + r_win : y1 - yi + r_win, x0 - xi + r_win : x1 - xi + r_win]

    return (
        torch.tensor(ctrls, dtype=torch.float32, device=device),
        torch.tensor(np.array(cols), dtype=torch.float32, device=device),
        torch.tensor(w_logits, dtype=torch.float32, device=device),
        torch.tensor(softs, dtype=torch.float32, device=device),
        torch.tensor(alps, dtype=torch.float32, device=device),
        torch.tensor(press, dtype=torch.float32, device=device),
    )


def _optimize_stage(
    target_np: np.ndarray,
    base_np: np.ndarray,
    n_strokes: int,
    steps: int,
    stage_name: str,
    layer_idx: int,
    device: torch.device,
    seed: int,
    weight_map_np: Optional[np.ndarray],
    chroma_cap: float = 1.0,
) -> Tuple[List[dict], np.ndarray]:
    if n_strokes <= 0 or steps <= 0:
        return [], base_np
    H, W, _ = target_np.shape
    target_t = torch.from_numpy(target_np).to(device)
    base_t = torch.from_numpy(base_np).to(device)
    w_spatial = torch.from_numpy(weight_map_np).to(device).unsqueeze(-1) if weight_map_np is not None else None
    grid_flat = _make_grid(H, device)
    w_table = torch.tensor(DISCRETE_WEIGHTS, dtype=torch.float32, device=device) * 0.5

    c0, col0, wl0, s0, a0, p0 = _init_stage_strokes(target_np, base_np, n_strokes, stage_name, device, seed, weight_map_np)
    s_cap = SOFT_MAX[stage_name]
    ctrl = torch.nn.Parameter(c0)
    col_logit = torch.nn.Parameter(torch.logit(col0.clamp(0.03, 0.97)))
    w_logit = torch.nn.Parameter(wl0)
    alpha_logit = torch.nn.Parameter(torch.logit(a0.clamp(0.05, 0.97)))
    if s_cap > 0.0:
        if stage_name == "fine":
            n_edge = int(0.65 * n_strokes)
            s_target = torch.empty_like(s0)
            s_target[:n_edge] = 0.04
            s_target[n_edge:] = 0.20
            s_init = (s_target / s_cap).clamp(0.04, 0.95)
        else:
            s_init = (s0 / s_cap).clamp(0.05, 0.95)
        soft_logit = torch.nn.Parameter(torch.logit(s_init))
    else:
        soft_logit = None
    press_logit = torch.nn.Parameter(torch.logit(p0.clamp(0.10, 0.95))) if stage_name == "micro" else None

    lr_c = {"broad": 1.2, "mid": 0.90, "fine": 0.65, "micro": 0.40}[stage_name]
    opt_params = [
        {"params": [ctrl], "lr": lr_c},
        {"params": [col_logit, alpha_logit], "lr": 0.14},
    ]
    if stage_name != "micro":
        opt_params.append({"params": [w_logit], "lr": 0.15})
    if soft_logit is not None:
        opt_params.append({"params": [soft_logit], "lr": 0.12})
    if press_logit is not None:
        opt_params.append({"params": [press_logit], "lr": 0.15})

    opt = torch.optim.Adam(opt_params)
    t_pool = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 4)
    tgx1, tgy1 = _sobel_grads(target_t)
    t_half = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    tgx2, tgy2 = _sobel_grads(t_half)
    edge_mag_t = torch.sqrt(tgx1.pow(2) + tgy1.pow(2)).mean(dim=1).squeeze(0)
    edge_mag_t = edge_mag_t / edge_mag_t.max().clamp_min(1e-4)

    w_masks = {
        "broad": [-1e4, -1e4, 0.0, 0.0],
        "mid": [-1e4, 0.0, 0.0, -1e4],
        "fine": [0.0, 0.0, -1e4, -1e4],
        "micro": [0.0, -1e4, -1e4, -1e4],
    }
    w_mask = torch.tensor(w_masks[stage_name], device=device)
    soft_zeros = torch.zeros(n_strokes, device=device)
    chunk = 24 if (H <= 160 and device.type in ("cuda", "mps")) else (16 if device.type in ("cuda", "mps") else 8)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        c_pts = ctrl.clamp(0.5, 99.5)
        cols = _clamp_chroma_tensor(torch.sigmoid(col_logit), chroma_cap)
        if stage_name == "micro":
            p_val = 0.08 + 0.85 * torch.sigmoid(press_logit)
            rads = 0.5 * (0.2 + 0.8 * p_val)
        else:
            probs = F.softmax(w_logit + w_mask, dim=-1)
            hard = F.one_hot(probs.argmax(dim=-1), num_classes=4).float()
            rads = ((hard - probs.detach() + probs) * w_table).sum(dim=-1)
        softs = (s_cap * torch.sigmoid(soft_logit)) if soft_logit is not None else soft_zeros
        alps = torch.sigmoid(alpha_logit)

        pred = _render_strokes_diff(
            grid_flat, H, W, c_pts, cols, alps, rads, softs, base_t,
            use_pressure=(stage_name == "micro"), chunk=chunk,
        )
        diff = (pred - target_t).abs()
        loss_fine = (diff * w_spatial).mean() if w_spatial is not None else diff.mean()
        p_pool = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 4)
        loss_coarse = (p_pool - t_pool).abs().mean()
        d2 = (c_pts[:, 2:] - 2.0 * c_pts[:, 1:-1] + c_pts[:, :-2]).pow(2).mean()

        # Anti-foldback penalty: suppress >90 deg segment reversals that cause drawing.js polygon kinks
        v = c_pts[:, 1:] - c_pts[:, :-1]
        vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-3)
        cos01 = (vn[:, 0] * vn[:, 1]).sum(dim=-1)
        cos12 = (vn[:, 1] * vn[:, 2]).sum(dim=-1)
        loss_fold = F.relu(-cos01).pow(2).mean() + F.relu(-cos12).pow(2).mean()

        if stage_name in ("fine", "micro"):
            pgx1, pgy1 = _sobel_grads(pred)
            p_half = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
            pgx2, pgy2 = _sobel_grads(p_half)
            le1 = ((pgx1 - tgx1).abs().mean() + (pgy1 - tgy1).abs().mean()) * 0.25
            le2 = ((pgx2 - tgx2).abs().mean() + (pgy2 - tgy2).abs().mean()) * 0.25
            ew = 0.60 if stage_name == "micro" else 0.45
            loss = loss_fine + 0.12 * loss_coarse + ew * (0.65 * le1 + 0.35 * le2) + 1e-4 * d2 + 0.006 * loss_fold
            if stage_name == "fine":
                # Keep edge-aligned fine strokes crisp while allowing smooth shading strokes to stay soft
                mid_xy = c_pts.mean(dim=1).detach()
                ix = (mid_xy[:, 0] * (W - 1) / 99.5).long().clamp(0, W - 1)
                iy = (mid_xy[:, 1] * (H - 1) / 99.5).long().clamp(0, H - 1)
                loss = loss + 0.025 * (softs * edge_mag_t[iy, ix]).mean()
        else:
            loss = loss_fine + 0.25 * loss_coarse + 1e-4 * d2 + 0.008 * loss_fold
        loss.backward()
        opt.step()

    strokes = []
    with torch.no_grad():
        c_pts = ctrl.clamp(0.5, 99.5)
        cols = _clamp_chroma_tensor(torch.sigmoid(col_logit), chroma_cap)
        alps = torch.sigmoid(alpha_logit)
        softs = (s_cap * torch.sigmoid(soft_logit)) if soft_logit is not None else soft_zeros
        if stage_name == "micro":
            p_val = 0.08 + 0.85 * torch.sigmoid(press_logit)
            rads = 0.5 * (0.2 + 0.8 * p_val)
        else:
            w_idx_t = (w_logit + w_mask).argmax(dim=-1)
            rads = w_table[w_idx_t]
        final_pred = _render_strokes_diff(
            grid_flat, H, W, c_pts, cols, alps, rads, softs, base_t,
            use_pressure=(stage_name == "micro"), chunk=chunk,
        ).clamp(0.0, 1.0).cpu().numpy()

        c_np = c_pts.cpu().numpy()
        col_np = cols.cpu().numpy()
        w_idx = (w_logit + w_mask).argmax(dim=-1).cpu().numpy()
        soft_np = softs.cpu().numpy()
        alp_np = alps.cpu().numpy()
        p_np = (0.08 + 0.85 * torch.sigmoid(press_logit)).cpu().numpy() if press_logit is not None else None

        for i in range(n_strokes):
            pts = [[round(float(x), 2), round(float(y), 2)] for x, y in c_np[i]]
            length = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(3))
            if (length < 0.12 if stage_name == "micro" else length < 0.40) or alp_np[i] < 0.08:
                continue
            s = {
                "color": rgb_to_hex(col_np[i]),
                "weight": 1 if stage_name == "micro" else int(DISCRETE_WEIGHTS[int(w_idx[i])]),
                "brush": "curved",
                "points": pts,
                "layer": layer_idx,
            }
            if p_np is not None:
                pv = round(float(p_np[i]), 2)
                s["pressure"] = [pv, pv, pv, pv]
            if soft_np[i] >= 0.08:
                s["softness"] = round(float(soft_np[i]), 2)
            if alp_np[i] <= 0.95:
                s["opacity"] = round(float(alp_np[i]), 2)
            strokes.append(s)
    return strokes, final_pred


def vectorize_image_diff(
    target_rgb: np.ndarray,
    device: torch.device,
    cfg: Optional[DiffVectorizerConfig] = None,
    on_strokes=None,
    on_progress=None,
) -> Tuple[dict, dict]:
    """
    Soft-blended pure-brushstroke 4-stage differentiable vectorizer (0 neural params).
    Runs on CUDA, Apple Silicon MPS, or CPU.
    """
    if cfg is None:
        cfg = DiffVectorizerConfig()
    t0 = time.perf_counter()

    if target_rgb.dtype == np.uint8:
        src_np = target_rgb.astype(np.float32) / 255.0
    else:
        src_np = np.clip(target_rgb.astype(np.float32), 0.0, 1.0)

    target_128 = cv2.resize(src_np, (128, 128), interpolation=cv2.INTER_AREA)
    target_192 = cv2.resize(src_np, (192, 192), interpolation=cv2.INTER_AREA)
    target_256 = cv2.resize(src_np, (256, 256), interpolation=cv2.INTER_AREA)

    tgt_chroma = target_256.max(axis=-1) - target_256.min(axis=-1)
    chroma_cap = float(np.percentile(tgt_chroma, 99.5)) * 1.10

    depth_128 = compute_pseudo_depth(target_128)
    focal_128 = compute_focal_weight(target_128, boost=max(0.0, cfg.focal_boost - 0.4))
    focal_192 = compute_focal_weight(target_192, boost=cfg.focal_boost + 0.2)
    focal_256 = compute_focal_weight(target_256, boost=cfg.focal_boost)

    bg_col = np.median(target_128.reshape(-1, 3), axis=0)
    bg_hex = rgb_to_hex(bg_col)
    cur_128 = np.broadcast_to(bg_col[None, None, :], (128, 128, 3)).copy()
    all_strokes: List[dict] = []

    # Layer 0: Adaptive horizon/gradient base
    l0 = fit_layer0_background(target_128, depth_128)
    for f in l0:
        all_strokes.append(f)
        rasterize_stroke_inplace(cur_128, f)
    if on_strokes is not None and l0:
        on_strokes(l0, "Layer 0: Horizon base")

    # Stage 1: Broad soft washes @ 128
    if on_progress is not None:
        on_progress("Stage 1/4: Optimizing broad soft washes...")
    s1, cur_128 = _optimize_stage(target_128, cur_128, cfg.n_broad, cfg.broad_steps, "broad", 0, device, cfg.seed + 10, focal_128, chroma_cap)
    all_strokes.extend(s1)
    if on_strokes is not None and s1:
        on_strokes(s1, "Stage 1/4: Broad soft washes")

    # Stage 2: Mid soft-blended brushwork @ 128
    if on_progress is not None:
        on_progress("Stage 2/4: Optimizing mid glazed brushwork...")
    s2, cur_128 = _optimize_stage(target_128, cur_128, cfg.n_mid, cfg.mid_steps, "mid", 1, device, cfg.seed + 20, focal_128, chroma_cap)
    all_strokes.extend(s2)
    if on_strokes is not None and s2:
        on_strokes(s2, "Stage 2/4: Mid glazed brushwork")

    # Stage 3: Fine feathered brushwork @ 192
    if on_progress is not None:
        on_progress("Stage 3/4: Optimizing fine feathered brushwork...")
    cur_192 = cv2.resize(cur_128, (192, 192), interpolation=cv2.INTER_LINEAR)
    s3, cur_192 = _optimize_stage(target_192, cur_192, cfg.n_fine, cfg.fine_steps, "fine", 2, device, cfg.seed + 30, focal_192, chroma_cap)
    all_strokes.extend(s3)
    if on_strokes is not None and s3:
        on_strokes(s3, "Stage 3/4: Fine feathered brushwork")

    # Stage 4: Micro tiny-dab focal liner @ 256
    if on_progress is not None:
        on_progress("Stage 4/4: Optimizing micro focal liner...")
    cur_256 = cv2.resize(cur_192, (256, 256), interpolation=cv2.INTER_LINEAR)
    s4, cur_256 = _optimize_stage(target_256, cur_256, cfg.n_micro, cfg.micro_steps, "micro", 2, device, cfg.seed + 40, focal_256, chroma_cap)
    all_strokes.extend(s4)
    if on_strokes is not None and s4:
        on_strokes(s4, "Stage 4/4: Micro focal liner")

    dt = time.perf_counter() - t0
    approx_psnr = float(-10.0 * math.log10(float(np.mean((target_256 - cur_256) ** 2)) + 1e-12))

    doc = {"version": 1, "background": bg_hex, "strokes": all_strokes}
    stats = {
        "time_s": round(dt, 2),
        "n_strokes": len(all_strokes),
        "n_broad": len(s1),
        "n_mid": len(s2),
        "n_fine": len(s3),
        "n_micro": len(s4),
        "approx_psnr": round(approx_psnr, 2),
    }
    return doc, stats
