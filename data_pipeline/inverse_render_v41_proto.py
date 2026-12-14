"""
Stage 0 v4 GPU Prototype (High-Fidelity Painterly WikiArt -> Native drawing.js):
  - Layer 0: Horizon gradient base + 24 depth-weighted atmospheric washes (painted UNDER foreground!)
  - Layer 1A: Depth Anything V2 Large + Saliency-Selected SAM 2.1 Base+ (top 64, parent-before-child
              back-to-front order) with automatic 4-mode gradient fitting (flat / down / right / out)
  - Layer 1B & 1C: 2-Round crisp residual sub-polygons at 256x256 (28 + 24 polygons, error-verified)
  - Layer 2A: 72 crisp Catmull-Rom brushwork strokes at 256x256 (weights {1, 3}, softness=0,
              multi-scale Sobel gradient-matching loss)
  - Layer 2B: 72 ultra-fine pressure-controlled liner strokes at 256x256 (weight=1, pressure in
              [0.15, 1.0] matching drawing.js radius = weight*(0.2+0.8*p)/2 -> down to 1.3px on 400x400!)
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForDepthEstimation,
    AutoProcessor,
    pipeline,
)

WASH_RES = 128
DETAIL_RES = 384
DISCRETE_WEIGHTS = [1.0, 3.0, 7.0, 20.0]

MEDIA_POS_PROMPTS = [
    "an oil painting on canvas with visible brushstrokes",
    "a watercolor or gouache painting on paper",
    "an acrylic or tempera painting of a scene",
    "a pastel or colored chalk painting",
    "an ink wash or expressive brushed sketch",
]
MEDIA_NEG_PROMPTS = [
    "a black and white photograph",
    "a marble or bronze sculpture",
    "a black and white etching or woodcut engraving print",
    "ceramic pottery or decorative furniture",
    "a technical diagram or text page",
]


def rgb_to_hex(rgb):
    r, g, b = [int(max(0, min(255, round(float(c) * 255.0)))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def render_drawing_via_node(doc, svg2drawing_mjs, tmp_json, out_png):
    Path(tmp_json).write_text(json.dumps(doc))
    subprocess.run(
        ["node", str(svg2drawing_mjs), "--render-json", str(tmp_json), str(out_png)],
        check=True,
    )
    return Image.open(out_png).convert("RGB")


def estimate_depth(depth_proc, depth_model, device, pil_img):
    inputs = depth_proc(images=pil_img, return_tensors="pt").to(device)
    with torch.inference_mode():
        pred = depth_model(**inputs).predicted_depth
    pred = F.interpolate(
        pred.unsqueeze(1).float(),
        size=(pil_img.height, pil_img.width),
        mode="bicubic",
        align_corners=False,
    ).squeeze()
    d = pred.cpu().numpy()
    d = (d - d.min()) / max(1e-6, d.max() - d.min())
    return d


def extract_sam2_masks(sam_pipe, pil_img):
    out = sam_pipe(
        pil_img,
        points_per_batch=64,
        points_per_side=32,
        pred_iou_thresh=0.68,
        stability_score_thresh=0.76,
    )
    masks = []
    for m in out["masks"]:
        arr = np.asarray(m, dtype=bool)
        if arr.ndim == 3:
            arr = arr[..., 0] > 0
        masks.append(arr)
    return masks


def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union)


def fit_layer0_background(target_np, depth_np):
    H, W, _ = target_np.shape
    bg_thresh = np.quantile(depth_np, 0.55)
    row_cols = np.zeros((H, 3), dtype=np.float32)
    for r in range(H):
        sel = depth_np[r] <= bg_thresh
        row_cols[r] = np.median(target_np[r, sel], axis=0) if sel.sum() >= W // 6 else np.median(target_np[r], axis=0)

    best_split, best_score = H // 2, -1.0
    for r in range(H // 5, 4 * H // 5):
        top, bot = row_cols[:r], row_cols[r:]
        score = len(top) * len(bot) * float(((top.mean(0) - bot.mean(0)) ** 2).sum())
        if score > best_score:
            best_score, best_split = score, r

    fills = []
    for r0, r1 in ((0, best_split), (best_split, H)):
        hb = max(1, (r1 - r0) // 4)
        c_top = np.median(row_cols[r0 : r0 + hb], axis=0)
        c_bot = np.median(row_cols[r1 - hb : r1], axis=0)
        y0, y1 = round(r0 * 100.0 / H, 2), round(r1 * 100.0 / H, 2)
        f = {
            "brush": "fill",
            "color": rgb_to_hex(c_top),
            "points": [[0, y0], [100, y0], [100, y1], [0, y1]],
            "layer": 0,
        }
        if np.linalg.norm(c_top - c_bot) > 0.035:
            f["gradient"] = {"to": rgb_to_hex(c_bot), "dir": "down"}
        fills.append(f)
    return fills


def depth_strata_fallback_masks(target_np, depth_np, existing_cov, n_bands=4, k_colors=3):
    H, W, _ = target_np.shape
    small_h, small_w = 160, 160
    t_sm = cv2.resize(target_np, (small_w, small_h), interpolation=cv2.INTER_AREA)
    d_sm = cv2.resize(depth_np, (small_w, small_h), interpolation=cv2.INTER_AREA)
    cov_sm = cv2.resize(existing_cov.astype(np.uint8), (small_w, small_h), interpolation=cv2.INTER_NEAREST) > 0

    lab = cv2.cvtColor((t_sm * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    edges = np.quantile(d_sm, np.linspace(0.0, 1.0, n_bands + 1))
    extra = []
    for b in range(n_bands):
        band = (d_sm >= edges[b]) & (d_sm <= edges[b + 1]) & (~cov_sm)
        if band.sum() < 100:
            continue
        ys, xs = np.where(band)
        feats = np.column_stack([lab[ys, xs], (ys / small_h) * 35.0, (xs / small_w) * 35.0]).astype(np.float32)
        K = min(k_colors, max(1, len(ys) // 100))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, _ = cv2.kmeans(feats, K, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        for cid in range(K):
            m_sm = np.zeros((small_h, small_w), dtype=np.uint8)
            sel = labels == cid
            m_sm[ys[sel], xs[sel]] = 255
            m_sm = cv2.morphologyEx(m_sm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            m_sm = cv2.morphologyEx(m_sm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            num_l, cc = cv2.connectedComponents(m_sm)
            for k in range(1, num_l):
                comp = (cc == k)
                if comp.sum() < 70:
                    continue
                m_full = cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                extra.append(m_full)
    return extra


def fit_best_gradient(m, target_np):
    """Fit flat vs linear (down, right) vs radial (out) gradient directly minimizing mask L1 error."""
    ys, xs = np.where(m)
    pix = target_np[ys, xs]  # (P, 3)
    c_flat = np.median(pix, axis=0)
    best_err = float(np.abs(pix - c_flat).mean())
    best_color, best_grad = c_flat, None

    if len(ys) < 40 or best_err < 0.025:
        return rgb_to_hex(best_color), best_grad

    y0, y1 = float(ys.min()), float(ys.max())
    x0, x1 = float(xs.min()), float(xs.max())
    ty = (ys - y0) / max(1.0, y1 - y0)
    tx = (xs - x0) / max(1.0, x1 - x0)
    # Radial distance from bbox center (matches SVG radialGradient cx=0.5 cy=0.5 r=0.5)
    tr = np.clip(np.sqrt(((tx - 0.5) * 2.0) ** 2 + ((ty - 0.5) * 2.0) ** 2), 0.0, 1.0)

    for direction, t in (("down", ty), ("right", tx), ("out", tr)):
        # Fast closed-form linear regression pix ~ c0*(1-t) + c1*t
        A = np.column_stack([1.0 - t, t])
        coef, _, _, _ = np.linalg.lstsq(A, pix, rcond=None)
        c0 = np.clip(coef[0], 0.0, 1.0)
        c1 = np.clip(coef[1], 0.0, 1.0)
        if np.linalg.norm(c0 - c1) < 0.06:
            continue
        pred = (1.0 - t[:, None]) * c0[None, :] + t[:, None] * c1[None, :]
        err = float(np.abs(pix - pred).mean())
        if err < best_err * 0.92:  # require >=8% improvement to justify gradient
            best_err = err
            best_color = c0
            best_grad = {"to": rgb_to_hex(c1), "dir": direction}

    return rgb_to_hex(best_color), best_grad


def mask_to_fill(m, target_np, grad_mag, layer=1, eps_frac=0.0055, max_verts=28, allow_soft=True):
    H, W, _ = target_np.shape
    u8 = m.astype(np.uint8) * 255
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    if peri < 5.0:
        return None
    approx = cv2.approxPolyDP(cnt, eps_frac * peri, True).reshape(-1, 2)
    if len(approx) > max_verts:
        approx = cv2.approxPolyDP(cnt, eps_frac * 1.9 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        return None

    pts = [[round(max(0.0, min(100.0, float(x * 100.0 / W))), 2),
            round(max(0.0, min(100.0, float(y * 100.0 / H))), 2)] for x, y in approx]

    color_hex, grad_obj = fit_best_gradient(m, target_np)
    f = {"brush": "fill", "color": color_hex, "points": pts, "layer": layer}
    if grad_obj is not None:
        f["gradient"] = grad_obj

    if allow_soft:
        border = cv2.dilate(u8, np.ones((3, 3), np.uint8)) - cv2.erode(u8, np.ones((3, 3), np.uint8))
        b_sel = border > 0
        if m.sum() > 0.06 * H * W and b_sel.sum() > 20:
            edge_strength = float(np.median(grad_mag[b_sel]))
            if edge_strength < 0.04:
                f["softness"] = 0.08
    return f


def order_masks_back_to_front(items):
    n = len(items)
    items = sorted(items, key=lambda x: (x[1], -x[2]))
    must_precede = [set() for _ in range(n)]
    in_deg = [0] * n
    for i in range(n):
        mi, ai = items[i][3], items[i][2]
        for j in range(n):
            if i == j:
                continue
            mj, aj = items[j][3], items[j][2]
            if aj < 0.72 * ai:
                inter = np.logical_and(mi, mj).sum()
                if inter >= 0.75 * aj:
                    must_precede[i].add(j)
                    in_deg[j] += 1

    ready = [i for i in range(n) if in_deg[i] == 0]
    ordered = []
    while ready:
        ready.sort(key=lambda idx: (items[idx][1], -items[idx][2]))
        u = ready.pop(0)
        ordered.append(items[u])
        for v in must_precede[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                ready.append(v)
    if len(ordered) < n:
        seen = {id(x[3]) for x in ordered}
        for it in items:
            if id(it[3]) not in seen:
                ordered.append(it)
    return ordered


def fit_layer1_regions(target_np, depth_np, raw_masks, grad_mag, max_regions=64):
    H, W, _ = target_np.shape
    total_px = H * W
    kernel5 = np.ones((5, 5), np.uint8)

    def score_and_dedup(masks):
        cands = []
        for m in masks:
            area = int(m.sum())
            if area < 0.0005 * total_px or area > 0.80 * total_px:
                continue
            d_med = float(np.median(depth_np[m]))
            u8 = m.astype(np.uint8)
            ring = (cv2.dilate(u8, kernel5) > 0) & (~m)
            c_in = np.median(target_np[m], axis=0)
            c_out = np.median(target_np[ring], axis=0) if ring.sum() >= 15 else np.median(target_np, axis=(0, 1))
            contrast = float(np.linalg.norm(c_in - c_out))
            saliency = ((area / total_px) ** 0.35) * (0.12 + contrast) * (0.45 + 0.55 * d_med)
            cands.append((saliency, d_med, area, m))
        cands.sort(key=lambda x: -x[0])
        dedup = []
        for item in cands:
            if any(mask_iou(item[3], prev[3]) > 0.85 for prev in dedup):
                continue
            dedup.append(item)
        return dedup

    sam_dedup = score_and_dedup(raw_masks)
    cov = np.zeros((H, W), dtype=bool)
    for _, _, _, m in sam_dedup:
        cov |= m
    cov_frac = float(cov.mean())

    fallback_used = 0
    if len(sam_dedup) < 14 or cov_frac < 0.55:
        extra = depth_strata_fallback_masks(target_np, depth_np, cov, n_bands=4, k_colors=3)
        fallback_used = len(extra)
        all_dedup = score_and_dedup([x[3] for x in sam_dedup] + extra)
    else:
        all_dedup = sam_dedup

    selected = all_dedup[:max_regions]
    ordered = order_masks_back_to_front(selected)

    fills, kept_masks = [], []
    for _, _, _, m in ordered:
        f = mask_to_fill(m, target_np, grad_mag, layer=1)
        if f is not None:
            fills.append(f)
            kept_masks.append(m)
    return fills, kept_masks, fallback_used


def fit_residual_polygons(target_np, cur_np, depth_np, grad_mag, max_polys=28, err_thresh=0.11, min_comp_px=18, k_max=10):
    """Extract crisp error-verified sub-polygons at 256x256 for missed details (windows, shadows, highlights, foliage)."""
    H, W, _ = target_np.shape
    err = np.abs(target_np - cur_np).mean(axis=-1)
    high = err > err_thresh
    if high.sum() < 0.008 * H * W:
        return []

    sh, sw = 256, 256
    t_sm = cv2.resize(target_np, (sw, sh), interpolation=cv2.INTER_AREA)
    e_sm = cv2.resize(err, (sw, sh), interpolation=cv2.INTER_AREA)
    h_sm = e_sm > err_thresh
    ys, xs = np.where(h_sm)
    if len(ys) < 90:
        return []

    lab = cv2.cvtColor((t_sm * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = np.column_stack([lab[ys, xs], (ys / sh) * 24.0, (xs / sw) * 24.0]).astype(np.float32)
    K = min(k_max, max(2, len(ys) // 160))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, _ = cv2.kmeans(feats, K, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    cands = []
    for cid in range(K):
        m_sm = np.zeros((sh, sw), dtype=np.uint8)
        sel = labels == cid
        m_sm[ys[sel], xs[sel]] = 255
        m_sm = cv2.morphologyEx(m_sm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        num_l, cc = cv2.connectedComponents(m_sm)
        for k in range(1, num_l):
            comp = (cc == k)
            if comp.sum() < min_comp_px:
                continue
            m_full = cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            c_med = np.median(target_np[m_full], axis=0)
            old_err = float(np.abs(target_np[m_full] - cur_np[m_full]).mean())
            new_err = float(np.abs(target_np[m_full] - c_med).mean())
            gain = (old_err - new_err) * int(m_full.sum())
            if old_err > 1e-4 and (old_err - new_err) / old_err >= 0.18:
                d_med = float(np.median(depth_np[m_full]))
                cands.append((gain, d_med, int(m_full.sum()), m_full))

    cands.sort(key=lambda x: -x[0])
    chosen = cands[:max_polys]
    chosen.sort(key=lambda x: (x[1], -x[2]))

    fills = []
    for _, _, _, m in chosen:
        f = mask_to_fill(m, target_np, grad_mag, layer=1, eps_frac=0.006, max_verts=20, allow_soft=False)
        if f is not None:
            fills.append(f)
    return fills


def make_grid(res, device):
    ys = torch.linspace(0.5, 99.5, res, device=device)
    xs = torch.linspace(0.5, 99.5, res, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).view(res * res, 2)


def sobel_grads(img_hwc):
    x = img_hwc.permute(2, 0, 1).unsqueeze(0)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=img_hwc.dtype, device=img_hwc.device)
    ky = kx.transpose(-1, -2)
    kx = kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=3)
    gy = F.conv2d(x, ky, padding=1, groups=3)
    return gx, gy


def catmull_rom_samples(ctrl_pts, steps_per_seg=3):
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


def render_strokes_cuda(grid_flat, H, W, ctrl_pts, colors, alphas, radii, softness, bg, use_pressure=False, chunk=8):
    N = ctrl_pts.shape[0]
    pts = catmull_rom_samples(ctrl_pts, steps_per_seg=3)
    S = pts.shape[1]
    t = torch.linspace(0.0, 1.0, S, device=ctrl_pts.device).view(1, S)

    if use_pressure:
        # In drawing.js, when pressure is specified, taper=1 and radius = weight*(0.2+0.8*p)/2
        r_eff = radii.unsqueeze(1).expand(N, S)
    else:
        edge = torch.minimum(t, 1.0 - t)
        taper = 0.3 + 0.7 * (edge / 0.25).clamp(0.0, 1.0)
        r_eff = radii.unsqueeze(1) * taper
    r_seg = 0.5 * (r_eff[:, :-1] + r_eff[:, 1:])

    a = pts[:, :-1, :]
    b = pts[:, 1:, :]
    ab = b - a
    ab2 = (ab * ab).sum(-1).clamp_min(1e-5)

    canvas = bg.view(H * W, 3).clone()
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        ac = a[s0:s1].unsqueeze(1)
        abc = ab[s0:s1].unsqueeze(1)
        ab2c = ab2[s0:s1].unsqueeze(1)
        rc = r_seg[s0:s1].unsqueeze(1)
        gf = grid_flat.unsqueeze(0).unsqueeze(2)

        proj = (((gf - ac) * abc).sum(-1) / ab2c).clamp(0.0, 1.0).unsqueeze(-1)
        dist = torch.linalg.norm(gf - (ac + proj * abc), dim=-1)

        soft_c = softness[s0:s1].view(-1, 1, 1)
        spread = 1.0 + 1.15 * soft_c
        min_nd = (dist / (rc * spread).clamp_min(0.14)).min(dim=-1).values

        sharp = 12.0 * (1.0 - 0.85 * softness[s0:s1]).view(-1, 1)
        cov = torch.sigmoid(sharp * (1.0 - min_nd))
        center_op = (1.0 - 0.45 * softness[s0:s1]).view(-1, 1)
        a_maps = alphas[s0:s1].view(-1, 1) * center_op * cov

        for k in range(s1 - s0):
            ak = a_maps[k].unsqueeze(-1)
            canvas = canvas * (1.0 - ak) + colors[s0 + k].view(1, 3) * ak
    return canvas.view(H, W, 3)


def init_stage_strokes(target_np, base_np, n_strokes, mode, device, seed=123, weight_map_np=None):
    H, W, _ = target_np.shape
    err = np.abs(target_np - base_np).mean(axis=-1)
    if weight_map_np is not None:
        err = err * weight_map_np
    gray_u8 = cv2.cvtColor((target_np * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gx_img = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy_img = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx_img * gx_img + gy_img * gy_img)
    edge_mag = edge_mag / max(1e-4, edge_mag.max())

    rng = np.random.default_rng(seed)
    ctrls, cols, w_logits, softs, alps, press = [], [], [], [], [], []
    err_work = err.copy()

    for idx_s in range(n_strokes):
        if mode in ("detail", "liner") and idx_s < int(0.60 * n_strokes):
            score_map = (err_work * (0.20 + 2.0 * edge_mag)) ** 2
        else:
            score_map = err_work ** 2
        p = score_map.ravel()
        if p.sum() < 1e-8:
            yi, xi = int(rng.integers(0, H)), int(rng.integers(0, W))
        else:
            idx = int(rng.choice(len(p), p=p / p.sum()))
            yi, xi = divmod(idx, W)

        x, y = (xi + 0.5) * 100.0 / W, (yi + 0.5) * 100.0 / H
        ang = math.atan2(float(gx_img[yi, xi]), -float(gy_img[yi, xi]))

        if mode == "wash":
            span = float(rng.uniform(12.0, 26.0))
            w_logits.append([-4.0, -2.0, 1.5, 1.0])  # weights {7, 20}
            softs.append(0.48)
            alps.append(0.68)
            press.append(1.0)
            rad = 10.0
        elif mode == "detail":
            span = float(rng.uniform(2.5, 7.5))
            w_logits.append([1.5, 1.0, -4.0, -6.0])  # weights {1, 3}
            softs.append(0.0)
            alps.append(0.92)
            press.append(1.0)
            rad = 3.5
        else:  # "liner": ultra-fine crisp weight=1 with learned pressure in [0.15, 1.0]
            span = float(rng.uniform(1.6, 5.5))
            w_logits.append([4.0, -4.0, -6.0, -6.0])  # weight 1 only
            softs.append(0.0)
            alps.append(0.94)
            press.append(0.45)
            rad = 2.6

        dx, dy = math.cos(ang) * span * 0.5, math.sin(ang) * span * 0.5
        ctrls.append([
            [x - dx, y - dy],
            [x - dx * 0.33, y - dy * 0.33],
            [x + dx * 0.33, y + dy * 0.33],
            [x + dx, y + dy],
        ])
        cols.append(target_np[yi, xi])
        yy, xx = np.ogrid[:H, :W]
        err_work *= 1.0 - 0.72 * np.exp(-((yy - yi) ** 2 + (xx - xi) ** 2) / (2 * rad * rad))

    return (
        torch.tensor(ctrls, dtype=torch.float32, device=device),
        torch.tensor(np.array(cols), dtype=torch.float32, device=device),
        torch.tensor(w_logits, dtype=torch.float32, device=device),
        torch.tensor(softs, dtype=torch.float32, device=device),
        torch.tensor(alps, dtype=torch.float32, device=device),
        torch.tensor(press, dtype=torch.float32, device=device),
    )


def optimize_stage_cuda(target_np, base_np, n_strokes, steps, mode, layer_idx, device, seed, weight_map_np=None):
    H, W, _ = target_np.shape
    target_t = torch.from_numpy(target_np).to(device)
    base_t = torch.from_numpy(base_np).to(device)
    w_spatial = torch.from_numpy(weight_map_np).to(device).unsqueeze(-1) if weight_map_np is not None else None
    grid_flat = make_grid(H, device)
    w_table = torch.tensor(DISCRETE_WEIGHTS, dtype=torch.float32, device=device) * 0.5

    c0, col0, wl0, s0, a0, p0 = init_stage_strokes(target_np, base_np, n_strokes, mode, device, seed, weight_map_np)
    ctrl = torch.nn.Parameter(c0)
    col_logit = torch.nn.Parameter(torch.logit(col0.clamp(0.03, 0.97)))
    w_logit = torch.nn.Parameter(wl0)
    alpha_logit = torch.nn.Parameter(torch.logit(a0.clamp(0.05, 0.97)))
    soft_logit = torch.nn.Parameter(torch.logit(s0.clamp(0.03, 0.97))) if mode == "wash" else None
    press_logit = torch.nn.Parameter(torch.logit(p0.clamp(0.15, 0.95))) if mode == "liner" else None

    opt_params = [
        {"params": [ctrl], "lr": 1.0 if mode == "wash" else (0.72 if mode == "detail" else 0.55)},
        {"params": [col_logit, alpha_logit], "lr": 0.12},
    ]
    if mode != "liner":
        opt_params.append({"params": [w_logit], "lr": 0.15})
    if soft_logit is not None:
        opt_params.append({"params": [soft_logit], "lr": 0.12})
    if press_logit is not None:
        opt_params.append({"params": [press_logit], "lr": 0.15})

    opt = torch.optim.Adam(opt_params)
    t_pool = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 4)
    if mode in ("detail", "liner"):
        tgx1, tgy1 = sobel_grads(target_t)
        t_half = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
        tgx2, tgy2 = sobel_grads(t_half)

    if mode == "wash":
        w_mask = torch.tensor([-1e4, -1e4, 0.0, 0.0], device=device)
    elif mode == "detail":
        w_mask = torch.tensor([0.0, 0.0, -1e4, -1e4], device=device)
    else:
        w_mask = torch.tensor([0.0, -1e4, -1e4, -1e4], device=device)

    chunk = 12 if H <= 128 else 8

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        c_pts = ctrl.clamp(0.5, 99.5)
        cols = torch.sigmoid(col_logit)
        if mode == "liner":
            # Exact drawing.js pressure formula: radius = 1.0 * (0.2 + 0.8 * p) / 2
            p_val = 0.15 + 0.85 * torch.sigmoid(press_logit)
            rads = 0.5 * (0.2 + 0.8 * p_val)
        else:
            probs = F.softmax(w_logit + w_mask, dim=-1)
            hard = F.one_hot(probs.argmax(dim=-1), num_classes=4).float()
            rads = ((hard - probs.detach() + probs) * w_table).sum(dim=-1)
        softs = torch.sigmoid(soft_logit) if soft_logit is not None else torch.zeros(n_strokes, device=device)
        alps = torch.sigmoid(alpha_logit)

        pred = render_strokes_cuda(
            grid_flat, H, W, c_pts, cols, alps, rads, softs, base_t,
            use_pressure=(mode == "liner"), chunk=chunk,
        )
        diff = (pred - target_t).abs()
        loss_fine = (diff * w_spatial).mean() if w_spatial is not None else diff.mean()
        p_pool = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 4)
        loss_coarse = (p_pool - t_pool).abs().mean()
        d2 = (c_pts[:, 2:] - 2 * c_pts[:, 1:-1] + c_pts[:, :-2]).pow(2).mean()
        if mode in ("detail", "liner"):
            pgx1, pgy1 = sobel_grads(pred)
            p_half = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
            pgx2, pgy2 = sobel_grads(p_half)
            loss_edge1 = ((pgx1 - tgx1).abs().mean() + (pgy1 - tgy1).abs().mean()) * 0.25
            loss_edge2 = ((pgx2 - tgx2).abs().mean() + (pgy2 - tgy2).abs().mean()) * 0.25
            ew = 0.70 if mode == "liner" else 0.50
            loss = loss_fine + 0.15 * loss_coarse + ew * (0.65 * loss_edge1 + 0.35 * loss_edge2) + 1e-4 * d2
        else:
            loss = loss_fine + 0.30 * loss_coarse + 1e-4 * d2
        loss.backward()
        opt.step()

    strokes = []
    with torch.no_grad():
        c_pts = ctrl.clamp(0.5, 99.5).cpu().numpy()
        cols = torch.sigmoid(col_logit).cpu().numpy()
        w_idx = (w_logit + w_mask).argmax(dim=-1).cpu().numpy()
        softs = torch.sigmoid(soft_logit).cpu().numpy() if soft_logit is not None else np.zeros(n_strokes)
        alps = torch.sigmoid(alpha_logit).cpu().numpy()
        p_vals = (0.15 + 0.85 * torch.sigmoid(press_logit)).cpu().numpy() if press_logit is not None else None
        for i in range(n_strokes):
            pts = [[round(float(x), 2), round(float(y), 2)] for x, y in c_pts[i]]
            length = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(3))
            if length < 0.6 or alps[i] < 0.08:
                continue
            s = {
                "color": rgb_to_hex(cols[i]),
                "weight": 1 if mode == "liner" else int(DISCRETE_WEIGHTS[int(w_idx[i])]),
                "brush": "curved",
                "points": pts,
                "layer": layer_idx,
            }
            if p_vals is not None:
                pv = round(float(p_vals[i]), 2)
                s["pressure"] = [pv, pv, pv, pv]
            if softs[i] >= 0.08:
                s["softness"] = round(float(softs[i]), 2)
            if alps[i] <= 0.95:
                s["opacity"] = round(float(alps[i]), 2)
            strokes.append(s)
    return strokes


def visualize_depth_and_masks(depth_np, masks):
    d_u8 = (depth_np * 255).clip(0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)[:, :, ::-1].copy()
    for m in masks:
        cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (255, 255, 255), 1)
    return Image.fromarray(vis)


@torch.inference_mode()
def precompute_media_text_feats(proc, model, device):
    all_texts = MEDIA_POS_PROMPTS + MEDIA_NEG_PROMPTS
    inp = proc(text=all_texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    feats = model.get_text_features(input_ids=inp["input_ids"])
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats.float()
    return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@torch.inference_mode()
def siglip_scores(proc, model, dtype, device, img_orig, img_final, media_text_feats):
    inputs = proc(images=[img_orig, img_final], return_tensors="pt").to(device)
    feats = model.get_image_features(pixel_values=inputs["pixel_values"].to(dtype))
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats.float()
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    recon_cos = float((feats[0] * feats[1]).sum().item())
    sims = (feats[0:1] @ media_text_feats.T).squeeze(0).cpu().numpy()
    n_pos = len(MEDIA_POS_PROMPTS)
    media_margin = float(sims[:n_pos].max() - sims[n_pos:].max())
    return recon_cos, media_margin


def make_grid_sheet(strips, out_path):
    if not strips:
        return
    w, h = strips[0].size
    sheet = Image.new("RGB", (w, h * len(strips)), (250, 250, 250))
    for i, im in enumerate(strips):
        sheet.paste(im, (0, i * h))
    sheet.save(out_path)


def process_image(img_path, slug, out_dir, svg2drawing_mjs, depth_proc, depth_model, sam_pipe, sig_proc, sig_model, media_feats, model_dtype, device, wash_strokes, detail_strokes, liner_strokes):
    t_total = time.perf_counter()
    pil_orig = Image.open(img_path).convert("RGB").resize((400, 400), Image.Resampling.LANCZOS)
    target_400 = np.asarray(pil_orig, dtype=np.float32) / 255.0
    target_wash = np.asarray(pil_orig.resize((WASH_RES, WASH_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    target_det = np.asarray(pil_orig.resize((DETAIL_RES, DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    gray_400 = cv2.cvtColor((target_400 * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad_mag = np.sqrt(cv2.Sobel(gray_400, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray_400, cv2.CV_32F, 0, 1, ksize=3) ** 2)

    # 1. Depth Anything V2 Large
    t0 = time.perf_counter()
    depth_400 = estimate_depth(depth_proc, depth_model, device, pil_orig)
    dt_depth = time.perf_counter() - t0

    # 2. Relaxed SAM 2.1 Base+
    t0 = time.perf_counter()
    raw_masks = extract_sam2_masks(sam_pipe, pil_orig)
    dt_sam = time.perf_counter() - t0

    # 3A. Layer 0: Horizon base + atmospheric washes UNDER foreground (weighted by 1 - depth)
    t0 = time.perf_counter()
    l0_base = fit_layer0_background(target_400, depth_400)
    doc_l0b = {"version": 1, "strokes": l0_base}
    l0b_png = render_drawing_via_node(doc_l0b, svg2drawing_mjs, out_dir / f"{slug}_l0b.json", out_dir / f"{slug}_l0b.png")
    base_wash = np.asarray(l0b_png.resize((WASH_RES, WASH_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    depth_wash = cv2.resize(depth_400, (WASH_RES, WASH_RES), interpolation=cv2.INTER_AREA)
    bg_weight = np.clip(1.25 - depth_wash, 0.25, 1.0).astype(np.float32)
    l0_washes = optimize_stage_cuda(
        target_wash, base_wash, wash_strokes, steps=60, mode="wash", layer_idx=0, device=device, seed=101, weight_map_np=bg_weight
    )
    l0 = l0_base + l0_washes

    # 3B. Layer 1A: Crisp Saliency-Selected SAM 2.1 Polygons (with 4-mode gradients!)
    l1_sam, kept_masks, fallback_n = fit_layer1_regions(target_400, depth_400, raw_masks, grad_mag, max_regions=64)
    doc_sam = {"version": 1, "strokes": l0 + l1_sam}
    sam_png = render_drawing_via_node(doc_sam, svg2drawing_mjs, out_dir / f"{slug}_sam.json", out_dir / f"{slug}_sam.png")
    sam_arr = np.asarray(sam_png, dtype=np.float32) / 255.0

    # 3C. Layer 1B & 1C: 2-Round Crisp Residual Sub-Polygons at 256x256
    l1_res1 = fit_residual_polygons(target_400, sam_arr, depth_400, grad_mag, max_polys=28, err_thresh=0.11, min_comp_px=18, k_max=10)
    doc_r1 = {"version": 1, "strokes": l0 + l1_sam + l1_res1}
    r1_png = render_drawing_via_node(doc_r1, svg2drawing_mjs, out_dir / f"{slug}_r1.json", out_dir / f"{slug}_r1.png")
    r1_arr = np.asarray(r1_png, dtype=np.float32) / 255.0

    l1_res2 = fit_residual_polygons(target_400, r1_arr, depth_400, grad_mag, max_polys=24, err_thresh=0.095, min_comp_px=10, k_max=10)
    doc_r2 = {"version": 1, "strokes": l0 + l1_sam + l1_res1 + l1_res2}
    r2_png = render_drawing_via_node(doc_r2, svg2drawing_mjs, out_dir / f"{slug}_r2.json", out_dir / f"{slug}_r2.png")
    r2_arr = np.asarray(r2_png, dtype=np.float32) / 255.0

    # 3D. Layer 1D (v4.1): 3rd Micro-Detail Residual Pass (eyes, windows, thin trunks, highlights)
    l1_res3 = fit_residual_polygons(target_400, r2_arr, depth_400, grad_mag, max_polys=28, err_thresh=0.075, min_comp_px=5, k_max=12)
    l1 = l1_sam + l1_res1 + l1_res2 + l1_res3
    doc_l01 = {"version": 1, "strokes": l0 + l1}
    l01_png = render_drawing_via_node(doc_l01, svg2drawing_mjs, out_dir / f"{slug}_l01.json", out_dir / f"{slug}_l01.png")
    dt_l01 = time.perf_counter() - t0

    # 4A. Pass 2A (Layer 2): Crisp Detail Brushwork Strokes at 384x384 (weights {1, 3}, softness=0)
    t0 = time.perf_counter()
    base_det1 = np.asarray(l01_png.resize((DETAIL_RES, DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    l2a = optimize_stage_cuda(target_det, base_det1, detail_strokes, steps=100, mode="detail", layer_idx=2, device=device, seed=202)
    doc_l2a = {"version": 1, "strokes": l0 + l1 + l2a}
    l2a_png = render_drawing_via_node(doc_l2a, svg2drawing_mjs, out_dir / f"{slug}_l2a.json", out_dir / f"{slug}_l2a.png")

    # 4B. Pass 2B (Layer 2): Ultra-Fine Pressure Liner Strokes at 384x384 (weight=1, pressure in [0.15, 1.0])
    base_det2 = np.asarray(l2a_png.resize((DETAIL_RES, DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    l2b = optimize_stage_cuda(target_det, base_det2, liner_strokes, steps=110, mode="liner", layer_idx=2, device=device, seed=303)
    dt_l2 = time.perf_counter() - t0

    # 5. Exact drawing.js render + metrics
    t0 = time.perf_counter()
    doc_final = {"version": 1, "strokes": l0 + l1 + l2a + l2b}
    final_png = render_drawing_via_node(doc_final, svg2drawing_mjs, out_dir / f"{slug}_final.json", out_dir / f"{slug}_final.png")
    dt_render = time.perf_counter() - t0
    dt_total = time.perf_counter() - t_total

    f_arr = np.asarray(final_png, dtype=np.float32) / 255.0
    l01_arr = np.asarray(l01_png, dtype=np.float32) / 255.0
    mae_l01 = float(np.abs(target_400 - l01_arr).mean())
    mae = float(np.abs(target_400 - f_arr).mean())
    psnr = float(-10.0 * np.log10(((target_400 - f_arr) ** 2).mean() + 1e-12))
    cos, media_margin = siglip_scores(sig_proc, sig_model, model_dtype, device, pil_orig, final_png, media_feats)
    n_pts = sum(len(s["points"]) for s in doc_final["strokes"])
    est_tok = len(doc_final["strokes"]) * 5 + n_pts * 2

    tile = 256
    vis_dm = visualize_depth_and_masks(depth_400, kept_masks).resize((tile, tile), Image.Resampling.LANCZOS)
    strip = Image.new("RGB", (tile * 4, tile + 22), (245, 245, 245))
    draw = ImageDraw.Draw(strip)
    for k, im in enumerate([pil_orig, vis_dm, l01_png, final_png]):
        strip.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (k * tile, 22))
    draw.text(
        (6, 4),
        f"{slug} | f={len(l0_base)+len(l1)} b={len(l0_washes)+len(l2a)+len(l2b)} | PSNR={psnr:.1f}dB cos={cos:.3f} | {dt_total:.1f}s",
        fill=(20, 20, 20),
    )
    strip.save(out_dir / f"{slug}_strip.png")

    return strip, {
        "slug": slug,
        "fills_sam": len(l0_base) + len(l1_sam),
        "fills_res": len(l1_res1) + len(l1_res2) + len(l1_res3),
        "fills": len(l0_base) + len(l1),
        "washes_bg": len(l0_washes),
        "details": len(l2a),
        "liners": len(l2b),
        "total_strokes": len(doc_final["strokes"]),
        "total_points": n_pts,
        "est_tokens": est_tok,
        "sam_raw_masks": len(raw_masks),
        "fallback_masks": fallback_n,
        "kept_masks": len(kept_masks),
        "mae_l01": round(mae_l01, 4),
        "mae_final": round(mae, 4),
        "psnr_final": round(psnr, 2),
        "siglip_cos": round(cos, 4),
        "media_margin": round(media_margin, 4),
        "time_depth_s": round(dt_depth, 3),
        "time_sam_s": round(dt_sam, 3),
        "time_l01_s": round(dt_l01, 3),
        "time_l2_s": round(dt_l2, 3),
        "time_render_s": round(dt_render, 3),
        "time_total_s": round(dt_total, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wikiart-dir", required=True)
    ap.add_argument("--cmp1-dir", default="")
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wash-strokes", type=int, default=24)
    ap.add_argument("--detail-strokes", type=int, default=84)
    ap.add_argument("--liner-strokes", type=int, default=104)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    model_dtype = torch.float32 if (device == "cpu" or is_volta) else torch.float16
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}) dtype={model_dtype} cudnn={torch.backends.cudnn.enabled}", flush=True)

    depth_ckpt = "depth-anything/Depth-Anything-V2-Large-hf"
    depth_proc = AutoImageProcessor.from_pretrained(depth_ckpt, local_files_only=True)
    depth_model = AutoModelForDepthEstimation.from_pretrained(depth_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()

    sam_pipe = pipeline(
        "mask-generation",
        model="facebook/sam2.1-hiera-base-plus",
        device=0 if device == "cuda" else -1,
        dtype=torch.float32,
    )

    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
    media_feats = precompute_media_text_feats(sig_proc, sig_model, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run_set(name, paths):
        sub = out_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        strips, rows = [], []
        plist = sorted(paths)
        for idx, p in enumerate(plist):
            strip, row = process_image(
                p, p.stem, sub, args.svg2drawing,
                depth_proc, depth_model, sam_pipe, sig_proc, sig_model, media_feats, model_dtype,
                device, args.wash_strokes, args.detail_strokes, args.liner_strokes,
            )
            strips.append(strip)
            rows.append(row)
            print(f"sample {idx+1}/{len(plist)} | {json.dumps(row)}", flush=True)
        make_grid_sheet(strips[:6], out_dir / f"{name}_contact_sheet_1.png")
        if len(strips) > 6:
            make_grid_sheet(strips[6:12], out_dir / f"{name}_contact_sheet_2.png")
        return rows

    wa_rows = run_set("wikiart", Path(args.wikiart_dir).glob("*.png"))
    cmp1_rows = run_set("cmp1", Path(args.cmp1_dir).glob("*.png")) if args.cmp1_dir and Path(args.cmp1_dir).exists() else []

    def agg(rows):
        if not rows:
            return {}
        return {
            "count": len(rows),
            "median_strokes": float(np.median([r["total_strokes"] for r in rows])),
            "median_tokens": float(np.median([r["est_tokens"] for r in rows])),
            "median_mae_l01": round(float(np.median([r["mae_l01"] for r in rows])), 4),
            "median_mae_final": round(float(np.median([r["mae_final"] for r in rows])), 4),
            "median_psnr": round(float(np.median([r["psnr_final"] for r in rows])), 2),
            "median_siglip_cos": round(float(np.median([r["siglip_cos"] for r in rows])), 4),
            "median_time_total_s": round(float(np.median([r["time_total_s"] for r in rows])), 2),
            "median_time_depth_s": round(float(np.median([r["time_depth_s"] for r in rows])), 3),
            "median_time_sam_s": round(float(np.median([r["time_sam_s"] for r in rows])), 3),
            "median_time_l2_s": round(float(np.median([r["time_l2_s"] for r in rows])), 3),
        }

    summary = {"wikiart": agg(wa_rows), "cmp1": agg(cmp1_rows), "details": {"wikiart": wa_rows, "cmp1": cmp1_rows}}
    (out_dir / "sbr_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps({"wikiart": summary["wikiart"], "cmp1": summary["cmp1"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
