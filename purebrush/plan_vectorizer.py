"""
Standalone 0-Parameter Deterministic Hybrid Native Vectorizer (384x384/256x256 -> drawing.js v1).

Zero pretrained models, zero PyTorch/transformers dependencies (pure NumPy + OpenCV).
Designed for fast, sharp focal details (eyes, beaks, whiskers, specular highlights):
  - Native 384x384 support (no premature 384 -> 256 downsampling)
  - Deterministic focal saliency weighting (border color-contrast + gentle center prior) so repetitive
    high-frequency backgrounds (e.g. birch trees) don't steal strokes from the focal subject
  - Layer 0: Horizon-split gradient base + broad atmospheric soft washes
  - Layer 1A: Multi-scale bilateral/LAB connected-component regions ordered back-to-front
  - Layer 1B-D: 4-round error-verified residual polygons down to micro focal details (eyes, glints)
  - Layer 2A/B/C: Isophote-aligned painterly brushwork (weight 3 & 1) PLUS a dedicated Layer 2C
    ultra-fine hairline liner pass (weight=1, pressure=0.18..0.38, nms_rad=1) guided by focal edges

Emits native floating-point drawing.js (version: 1) JSON directly without codec quantization.
"""
from dataclasses import dataclass
import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class VectorizerConfig:
    target_strokes: int = 900       # total stroke budget (accepted strokes typically ~500-650)
    l0_washes: int = 6              # broad atmospheric washes on L0
    l1_coarse_ratio: float = 0.18   # fraction of budget for L1A coarse/mid regions
    l1_resid_ratio: float = 0.34    # fraction of budget for L1B-D residual detail polygons
    l2_stroke_ratio: float = 0.48   # fraction of budget for L2A/B/C painterly + hairline liner strokes
    max_verts_coarse: int = 28
    max_verts_resid: int = 20
    eps_frac_coarse: float = 0.0050
    eps_frac_resid: float = 0.0055
    resid_rounds: int = 4
    focal_boost: float = 1.6        # max extra weight for focal subject vs repetitive background
    time_budget_s: float = 0.0      # optional soft CPU budget (0 = unlimited)
    seed: int = 42


def rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(max(0, min(255, round(float(c) * 255.0)))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def compute_pseudo_depth(target_np: np.ndarray) -> np.ndarray:
    H, W, _ = target_np.shape
    y_grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)
    hsv = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    sat = hsv[:, :, 1]
    gray = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    gmag = cv2.GaussianBlur(gmag, (15, 15), 0)
    gmag = gmag / (float(gmag.max()) + 1e-6)
    depth = 0.60 * y_grad + 0.20 * sat + 0.20 * gmag
    return np.clip(depth, 0.0, 1.0)


def compute_grad_mag(target_np: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy) * 0.25


def compute_focal_weight(target_np: np.ndarray, boost: float = 1.6) -> np.ndarray:
    """
    Fast deterministic focal saliency map in [1.0, 1.0 + boost]:
    Combines border color-contrast (LAB distance from image border median) + gentle center Gaussian
    so focal subjects (fox face, owl eyes, teapot highlights) beat repetitive background clutter.
    """
    if boost <= 0.0:
        return np.ones(target_np.shape[:2], dtype=np.float32)
    H, W, _ = target_np.shape
    lab = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    bw = max(4, min(H, W) // 16)
    border_pix = np.concatenate(
        [
            lab[:bw, :, :].reshape(-1, 3),
            lab[-bw:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pix, axis=0)
    col_dist = np.linalg.norm(lab - bg_med[None, None, :], axis=-1)
    col_dist = cv2.GaussianBlur(col_dist, (15, 15), 0)
    col_dist = col_dist / (float(np.percentile(col_dist, 98)) + 1e-6)
    col_dist = np.clip(col_dist, 0.0, 1.0)

    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    center = np.exp(-((xx * xx + yy * yy) / (2.0 * 0.58 * 0.58)))
    sal = 0.55 * col_dist + 0.45 * center
    return (1.0 + boost * sal).astype(np.float32)


def rasterize_stroke_inplace(canvas: np.ndarray, stroke: dict) -> None:
    """Fast approximate NumPy/OpenCV rasterizer matching drawing.js v1 semantics."""
    H, W, _ = canvas.shape
    brush = stroke["brush"]
    pts = stroke["points"]
    if len(pts) < 2:
        return
    c0 = hex_to_rgb(stroke["color"])
    opacity = float(stroke.get("opacity", 1.0))

    if brush == "fill" and len(pts) >= 3:
        poly = np.array([[p[0] * W / 100.0, p[1] * H / 100.0] for p in pts], dtype=np.int32)
        x0 = max(0, int(poly[:, 0].min()) - 2)
        x1 = min(W, int(poly[:, 0].max()) + 3)
        y0 = max(0, int(poly[:, 1].min()) - 2)
        y1 = min(H, int(poly[:, 1].max()) + 3)
        if x1 <= x0 or y1 <= y0:
            return
        bh, bw = y1 - y0, x1 - x0
        local_poly = poly - np.array([[x0, y0]], dtype=np.int32)
        mask_u8 = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [local_poly], 255)
        alpha = mask_u8.astype(np.float32) / 255.0

        soft = float(stroke.get("softness", 0.0))
        if soft > 0.0:
            k = max(3, int(round(soft * min(H, W) * 0.35)) | 1)
            k = min(k, 31)
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        alpha = (alpha * opacity)[:, :, None]

        grad = stroke.get("gradient")
        if grad is not None:
            c1 = hex_to_rgb(grad["to"])
            d = grad.get("dir", "down")
            if d == "down":
                t = np.linspace(0.0, 1.0, bh, dtype=np.float32)[:, None] * np.ones((1, bw), dtype=np.float32)
            elif d == "right":
                t = np.ones((bh, 1), dtype=np.float32) * np.linspace(0.0, 1.0, bw, dtype=np.float32)[None, :]
            else:
                ty = np.linspace(-1.0, 1.0, bh, dtype=np.float32)[:, None]
                tx = np.linspace(-1.0, 1.0, bw, dtype=np.float32)[None, :]
                t = np.clip(np.sqrt(tx * tx + ty * ty), 0.0, 1.0)
            fill_rgb = (1.0 - t[:, :, None]) * c0[None, None, :] + t[:, :, None] * c1[None, None, :]
        else:
            fill_rgb = c0[None, None, :]

        sub = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = sub * (1.0 - alpha) + fill_rgb * alpha

    elif brush == "curved":
        weight = float(stroke.get("weight", 1.0))
        press = stroke.get("pressure")
        scale = W / 100.0
        px_pts = np.array([[p[0] * scale, p[1] * scale] for p in pts], dtype=np.float32)
        pad = int(math.ceil(weight * scale)) + 3
        x0 = max(0, int(px_pts[:, 0].min()) - pad)
        x1 = min(W, int(px_pts[:, 0].max()) + pad + 1)
        y0 = max(0, int(px_pts[:, 1].min()) - pad)
        y1 = min(H, int(px_pts[:, 1].max()) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        bh, bw = y1 - y0, x1 - x0
        mask_u8 = np.zeros((bh, bw), dtype=np.uint8)
        for i in range(len(px_pts) - 1):
            p0 = (int(round(px_pts[i, 0] - x0)), int(round(px_pts[i, 1] - y0)))
            p1 = (int(round(px_pts[i + 1, 0] - x0)), int(round(px_pts[i + 1, 1] - y0)))
            if press is not None and len(press) == len(px_pts):
                pm = 0.5 * (float(press[i]) + float(press[i + 1]))
            else:
                pm = 1.0
            diam = max(1, int(round(weight * (0.2 + 0.8 * pm) * scale)))
            cv2.line(mask_u8, p0, p1, 255, thickness=diam, lineType=cv2.LINE_AA)
        alpha = (mask_u8.astype(np.float32) / 255.0 * opacity)[:, :, None]
        sub = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = sub * (1.0 - alpha) + c0[None, None, :] * alpha


def rasterize_doc(doc: dict, size: int = 256) -> np.ndarray:
    bg = hex_to_rgb(doc.get("background", "#ffffff"))
    canvas = np.broadcast_to(bg[None, None, :], (size, size, 3)).copy()
    for s in doc.get("strokes", []):
        rasterize_stroke_inplace(canvas, s)
    return canvas


def fit_layer0_background(target_np: np.ndarray, depth_np: np.ndarray) -> List[dict]:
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
            "points": [[0.0, y0], [100.0, y0], [100.0, y1], [0.0, y1]],
            "layer": 0,
        }
        if np.linalg.norm(c_top - c_bot) > 0.035:
            f["gradient"] = {"to": rgb_to_hex(c_bot), "dir": "down"}
        fills.append(f)

    # Portrait-safe check: only keep a sharp 2-rect horizon split if it clearly beats
    # a single smooth vertical gradient in 2D L1 error (avoids cutting across portraits).
    canvas_split = np.zeros_like(target_np)
    for f in fills:
        rasterize_stroke_inplace(canvas_split, f)
    err_split = float(np.abs(target_np - canvas_split).mean())

    bw = max(4, H // 8)
    s_top = np.median(target_np[:bw].reshape(-1, 3), axis=0)
    s_bot = np.median(target_np[-bw:].reshape(-1, 3), axis=0)
    f_single = {
        "brush": "fill",
        "color": rgb_to_hex(s_top),
        "points": [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]],
        "layer": 0,
    }
    if np.linalg.norm(s_top - s_bot) > 0.035:
        f_single["gradient"] = {"to": rgb_to_hex(s_bot), "dir": "down"}
    canvas_single = np.zeros_like(target_np)
    rasterize_stroke_inplace(canvas_single, f_single)
    err_single = float(np.abs(target_np - canvas_single).mean())

    if err_split < 0.88 * err_single:
        return fills
    return [f_single]


def fit_best_gradient(m: np.ndarray, target_np: np.ndarray) -> Tuple[str, Optional[dict]]:
    ys, xs = np.where(m)
    pix = target_np[ys, xs]
    c_flat = np.median(pix, axis=0)
    best_err = float(np.abs(pix - c_flat).mean())
    best_color, best_grad = c_flat, None

    if len(ys) < 40 or best_err < 0.025:
        return rgb_to_hex(best_color), best_grad

    y0, y1 = float(ys.min()), float(ys.max())
    x0, x1 = float(xs.min()), float(xs.max())
    ty = (ys - y0) / max(1.0, y1 - y0)
    tx = (xs - x0) / max(1.0, x1 - x0)
    tr = np.clip(np.sqrt(((tx - 0.5) * 2.0) ** 2 + ((ty - 0.5) * 2.0) ** 2), 0.0, 1.0)

    for direction, t in (("down", ty), ("right", tx), ("out", tr)):
        A = np.column_stack([1.0 - t, t])
        coef, _, _, _ = np.linalg.lstsq(A, pix, rcond=None)
        c0 = np.clip(coef[0], 0.0, 1.0)
        c1 = np.clip(coef[1], 0.0, 1.0)
        if np.linalg.norm(c0 - c1) < 0.055:
            continue
        pred = (1.0 - t[:, None]) * c0[None, :] + t[:, None] * c1[None, :]
        err = float(np.abs(pix - pred).mean())
        if err < best_err * 0.92:
            best_err = err
            best_color = c0
            best_grad = {"to": rgb_to_hex(c1), "dir": direction}

    return rgb_to_hex(best_color), best_grad


def mask_to_fill(
    m: np.ndarray,
    target_np: np.ndarray,
    grad_mag: np.ndarray,
    layer: int = 1,
    eps_frac: float = 0.0050,
    max_verts: int = 28,
    allow_soft: bool = True,
) -> Optional[dict]:
    H, W, _ = target_np.shape
    u8 = m.astype(np.uint8) * 255
    if int(m.sum()) >= 25:
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    if peri < 3.5:
        return None
    approx = cv2.approxPolyDP(cnt, eps_frac * peri, True).reshape(-1, 2)
    if len(approx) > max_verts:
        approx = cv2.approxPolyDP(cnt, eps_frac * 1.9 * peri, True).reshape(-1, 2)
    if len(approx) > max_verts:
        step = max(1, len(approx) // max_verts)
        approx = approx[::step][:max_verts]
    if len(approx) < 3:
        # Tiny focal spot (e.g. eye/specular glint): use minAreaRect 4-corner quad
        rect = cv2.boxPoints(cv2.minAreaRect(cnt))
        approx = rect

    pts = [
        [
            round(max(0.0, min(100.0, float(x * 100.0 / W))), 2),
            round(max(0.0, min(100.0, float(y * 100.0 / H))), 2),
        ]
        for x, y in approx
    ]

    color_hex, grad_obj = fit_best_gradient(m, target_np)
    f = {"brush": "fill", "color": color_hex, "points": pts, "layer": layer}
    if grad_obj is not None:
        f["gradient"] = grad_obj

    if allow_soft:
        border = cv2.dilate(u8, np.ones((3, 3), np.uint8)) - cv2.erode(u8, np.ones((3, 3), np.uint8))
        b_sel = border > 0
        if m.sum() > 0.05 * H * W and b_sel.sum() > 20:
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
            if aj < 0.78 * ai:
                inter = int(np.logical_and(mi, mj).sum())
                if inter >= 0.72 * aj:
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


def extract_multiscale_regions(
    target_np: np.ndarray,
    depth_np: np.ndarray,
    focal_w: np.ndarray,
    max_regions: int,
    seed: int = 42,
) -> list:
    H, W, _ = target_np.shape
    total_px = H * W
    u8_rgb = (target_np * 255.0).clip(0, 255).astype(np.uint8)
    smooth = cv2.bilateralFilter(u8_rgb, d=7, sigmaColor=32, sigmaSpace=32)
    lab_full = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)

    cv2.setRNGSeed(seed)
    raw_masks = []
    for sh, K, xy_w, min_px in ((128, 10, 22.0, 45), (160, 22, 38.0, 24)):
        lab_sm = cv2.resize(lab_full, (sh, sh), interpolation=cv2.INTER_AREA)
        yy, xx = np.mgrid[0:sh, 0:sh].astype(np.float32)
        feats = np.stack(
            [lab_sm[:, :, 0], lab_sm[:, :, 1], lab_sm[:, :, 2], (yy / sh) * xy_w, (xx / sh) * xy_w],
            axis=-1,
        ).reshape(-1, 5)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, _ = cv2.kmeans(feats, K, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(sh, sh)
        k_open = np.ones((2, 2), np.uint8)
        for cid in range(K):
            m_sm = (labels == cid).astype(np.uint8) * 255
            m_sm = cv2.morphologyEx(m_sm, cv2.MORPH_OPEN, k_open)
            num_l, cc = cv2.connectedComponents(m_sm)
            for k in range(1, num_l):
                comp = cc == k
                if int(comp.sum()) < min_px:
                    continue
                m_full = cv2.resize(comp.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                raw_masks.append(m_full)

    kernel5 = np.ones((5, 5), np.uint8)
    cands = []
    for m in raw_masks:
        area = int(m.sum())
        if area < 0.0003 * total_px or area > 0.78 * total_px:
            continue
        d_med = float(np.median(depth_np[m]))
        f_med = float(np.median(focal_w[m]))
        u8 = m.astype(np.uint8)
        ring = (cv2.dilate(u8, kernel5) > 0) & (~m)
        c_in = np.median(target_np[m], axis=0)
        c_out = np.median(target_np[ring], axis=0) if ring.sum() >= 15 else np.median(target_np, axis=(0, 1))
        contrast = float(np.linalg.norm(c_in - c_out))
        saliency = ((area / total_px) ** 0.35) * (0.10 + contrast) * (0.45 + 0.55 * d_med) * f_med
        cands.append((saliency, d_med, area, m))

    cands.sort(key=lambda x: -x[0])
    dedup = []
    for item in cands:
        m_i = item[3]
        dup = False
        for prev in dedup:
            inter = int(np.logical_and(m_i, prev[3]).sum())
            if inter == 0:
                continue
            union = item[2] + prev[2] - inter
            if inter / max(1, union) > 0.82:
                dup = True
                break
        if not dup:
            dedup.append(item)
        if len(dedup) >= max_regions:
            break

    return order_masks_back_to_front(dedup)


def fit_residual_round(
    target_np: np.ndarray,
    cur_np: np.ndarray,
    depth_np: np.ndarray,
    grad_mag: np.ndarray,
    focal_w: np.ndarray,
    max_polys: int,
    err_thresh: float,
    min_comp_px: int,
    k_max: int,
    eps_frac: float,
    max_verts: int,
    layer: int = 1,
    allow_soft: bool = False,
    seed: int = 42,
) -> List[dict]:
    """Extract crisp error-verified residual polygons with focal saliency ranking."""
    H, W, _ = target_np.shape
    err = np.abs(target_np - cur_np).mean(axis=-1)
    high = err > err_thresh
    if int(high.sum()) < max(24, int(0.001 * H * W)):
        return []

    ys, xs = np.where(high)
    if len(ys) < max(20, min_comp_px * 2):
        return []

    lab = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = np.column_stack([lab[ys, xs], (ys / float(H)) * 30.0, (xs / float(W)) * 30.0]).astype(np.float32)
    K = min(k_max, max(2, len(ys) // max(30, min_comp_px * 4)))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, _ = cv2.kmeans(feats, K, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()

    cands = []
    for cid in range(K):
        m_u8 = np.zeros((H, W), dtype=np.uint8)
        sel = labels == cid
        m_u8[ys[sel], xs[sel]] = 255
        if min_comp_px >= 14:
            m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        num_l, cc = cv2.connectedComponents(m_u8)
        for k in range(1, num_l):
            comp = cc == k
            area = int(comp.sum())
            if area < min_comp_px:
                continue
            c_med = np.median(target_np[comp], axis=0)
            old_err = float(np.abs(target_np[comp] - cur_np[comp]).mean())
            new_err = float(np.abs(target_np[comp] - c_med).mean())
            f_boost = float(np.mean(focal_w[comp]))
            # Slightly sublinear area exponent (0.85) so crisp small eyes/highlights compete with big slabs
            gain = (old_err - new_err) * (area ** 0.85) * f_boost
            if old_err > 1e-4 and (old_err - new_err) / old_err >= 0.15:
                d_med = float(np.median(depth_np[comp]))
                cands.append((gain, d_med, area, comp))

    cands.sort(key=lambda x: -x[0])
    chosen = cands[:max_polys]
    chosen.sort(key=lambda x: (x[1], -x[2]))

    fills = []
    for _, _, _, m in chosen:
        f = mask_to_fill(
            m, target_np, grad_mag, layer=layer, eps_frac=eps_frac, max_verts=max_verts, allow_soft=allow_soft
        )
        if f is not None:
            fills.append(f)
    return fills


def fit_layer2_painterly_strokes(
    target_np: np.ndarray,
    cur_np: np.ndarray,
    grad_mag: np.ndarray,
    focal_w: np.ndarray,
    max_strokes: int,
    deadline: Optional[float] = None,
    on_strokes=None,
) -> List[dict]:
    """
    3-phase Layer 2 brushwork:
      - L2A: Medium painterly strokes (weight=3, pressure 0.45..0.95)
      - L2B: Fine detail strokes (weight=1, pressure 0.45..0.95)
      - L2C: Ultra-fine hairline focal liner (weight=1, pressure 0.18..0.38, nms_rad=1)
             guided by focal_w * (1 + 2.5 * grad_mag) for razor-sharp eyes, beaks, and highlights!
    """
    if max_strokes <= 0:
        return []
    H, W, _ = target_np.shape
    scale = W / 256.0
    gray = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx_s = cv2.GaussianBlur(gx, (5, 5), 0)
    gy_s = cv2.GaussianBlur(gy, (5, 5), 0)
    gmag_s = np.sqrt(gx_s * gx_s + gy_s * gy_s) + 1e-6
    tx_field = -gy_s / gmag_s
    ty_field = gx_s / gmag_s

    g_norm = grad_mag / (float(np.percentile(grad_mag, 98)) + 1e-6)
    g_norm = np.clip(g_norm, 0.0, 1.0)

    n_med = int(round(max_strokes * 0.22))
    n_fine = int(round(max_strokes * 0.33))
    n_hair = max(0, max_strokes - n_med - n_fine)

    # (budget, weight, step_len, max_steps, col_tol, nms_rad, p_min, p_max, edge_boost)
    phases = [
        (n_med, 3, 5.2 * scale, 6, 0.16, max(4, int(round(5 * scale))), 0.45, 0.95, 0.5),
        (n_fine, 1, 3.2 * scale, 7, 0.14, max(2, int(round(3 * scale))), 0.42, 0.92, 1.2),
        (n_hair, 1, 2.0 * scale, 6, 0.12, max(1, int(round(1.5 * scale))), 0.18, 0.38, 2.5),
    ]

    strokes = []
    phase_names = ["Layer 2A: Medium brushwork", "Layer 2B: Fine brushwork", "Layer 2C: Hairline focal details"]
    for p_idx, (budget, weight, step_len, max_steps, col_tol, nms_rad, p_min, p_max, e_boost) in enumerate(phases):
        if budget <= 0:
            continue
        weight_map = focal_w * (1.0 + e_boost * g_norm)
        err_map = np.mean((target_np - cur_np) ** 2, axis=-1) * weight_map
        chunk = max(10, budget // 5)
        placed = 0
        attempts = 0
        max_attempts = budget * 3
        emit_buf = []

        while placed < budget and attempts < max_attempts:
            if deadline is not None and time.perf_counter() >= deadline:
                return strokes
            if attempts > 0 and placed > 0 and placed % chunk == 0:
                err_map = np.mean((target_np - cur_np) ** 2, axis=-1) * weight_map
            attempts += 1

            flat_idx = int(np.argmax(err_map))
            peak_err = float(err_map.ravel()[flat_idx])
            if peak_err < 0.0008:
                break
            sy, sx = divmod(flat_idx, W)
            y0_s, y1_s = max(0, sy - nms_rad), min(H, sy + nms_rad + 1)
            x0_s, x1_s = max(0, sx - nms_rad), min(W, sx + nms_rad + 1)
            err_map[y0_s:y1_s, x0_s:x1_s] = 0.0

            seed_col = target_np[sy, sx]

            def trace_dir(sign: float):
                pts_dir = []
                cx, cy = float(sx), float(sy)
                vx, vy = float(tx_field[sy, sx]) * sign, float(ty_field[sy, sx]) * sign
                for _ in range(max_steps // 2):
                    nx = cx + vx * step_len
                    ny = cy + vy * step_len
                    ix, iy = int(round(nx)), int(round(ny))
                    if ix < 1 or ix >= W - 1 or iy < 1 or iy >= H - 1:
                        break
                    c_here = target_np[iy, ix]
                    if float(np.abs(c_here - seed_col).mean()) > col_tol:
                        break
                    pts_dir.append((nx, ny))
                    ntx, nty = float(tx_field[iy, ix]), float(ty_field[iy, ix])
                    if ntx * vx + nty * vy < 0.0:
                        ntx, nty = -ntx, -nty
                    vx = 0.6 * vx + 0.4 * ntx
                    vy = 0.6 * vy + 0.4 * nty
                    vn = math.hypot(vx, vy) + 1e-6
                    vx, vy = vx / vn, vy / vn
                    cx, cy = nx, ny
                return pts_dir

            back = trace_dir(-1.0)
            fwd = trace_dir(1.0)
            poly = list(reversed(back)) + [(float(sx), float(sy))] + fwd
            if len(poly) < 2:
                dx = float(tx_field[sy, sx]) * (step_len * 0.55)
                dy = float(ty_field[sy, sx]) * (step_len * 0.55)
                poly = [
                    (max(0.0, min(W - 1.0, sx - dx)), max(0.0, min(H - 1.0, sy - dy))),
                    (float(sx), float(sy)),
                    (max(0.0, min(W - 1.0, sx + dx)), max(0.0, min(H - 1.0, sy + dy))),
                ]

            cols = [target_np[int(round(py)), int(round(px))] for px, py in poly]
            s_col = np.median(np.stack(cols, axis=0), axis=0)

            n_p = len(poly)
            if n_p == 2:
                pm = round(0.5 * (p_min + p_max), 2)
                press = [pm, pm]
            else:
                press = [
                    round(p_min + (p_max - p_min) * math.sin(math.pi * i / float(n_p - 1)), 2)
                    for i in range(n_p)
                ]

            stroke = {
                "brush": "curved",
                "color": rgb_to_hex(s_col),
                "weight": int(weight),
                "opacity": 0.90 if weight >= 3 else 0.96,
                "pressure": press,
                "points": [
                    [
                        round(max(0.0, min(100.0, px * 100.0 / W)), 2),
                        round(max(0.0, min(100.0, py * 100.0 / H)), 2),
                    ]
                    for px, py in poly
                ],
                "layer": 2,
            }

            xs_p = [p[0] for p in poly]
            ys_p = [p[1] for p in poly]
            pad = int(math.ceil(weight * W / 100.0)) + 3
            bx0 = max(0, int(min(xs_p)) - pad)
            bx1 = min(W, int(max(xs_p)) + pad + 1)
            by0 = max(0, int(min(ys_p)) - pad)
            by1 = min(H, int(max(ys_p)) + pad + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue

            old_patch = cur_np[by0:by1, bx0:bx1].copy()
            old_mse = float(np.mean((target_np[by0:by1, bx0:bx1] - old_patch) ** 2))
            rasterize_stroke_inplace(cur_np, stroke)
            new_mse = float(np.mean((target_np[by0:by1, bx0:bx1] - cur_np[by0:by1, bx0:bx1]) ** 2))
            if new_mse < old_mse * 0.985:
                strokes.append(stroke)
                placed += 1
                if on_strokes is not None:
                    on_strokes([stroke], phase_names[p_idx])
            else:
                cur_np[by0:by1, bx0:bx1] = old_patch

    return strokes


def vectorize_image(
    target_rgb: np.ndarray,
    cfg: Optional[VectorizerConfig] = None,
    on_strokes=None,
) -> Tuple[dict, dict]:
    """
    Convert an RGB image (H x W x 3, float32 in [0, 1] or uint8 in [0, 255], e.g. 256x256 or 384x384)
    into a valid standalone native drawing.js (version: 1) document.
    """
    if cfg is None:
        cfg = VectorizerConfig()
    t0 = time.perf_counter()
    deadline = (t0 + cfg.time_budget_s) if cfg.time_budget_s > 0.0 else None

    if target_rgb.dtype == np.uint8:
        target_np = target_rgb.astype(np.float32) / 255.0
    else:
        target_np = np.clip(target_rgb.astype(np.float32), 0.0, 1.0)
    H, W, _ = target_np.shape
    area_scale = (H * W) / float(256 * 256)

    depth_np = compute_pseudo_depth(target_np)
    grad_mag = compute_grad_mag(target_np)
    focal_w = compute_focal_weight(target_np, boost=cfg.focal_boost)

    bg_col = np.median(target_np.reshape(-1, 3), axis=0)
    bg_hex = rgb_to_hex(bg_col)
    cur_np = np.broadcast_to(bg_col[None, None, :], (H, W, 3)).copy()

    all_strokes: List[dict] = []

    # 1. Layer 0: Horizon gradient split + broad soft washes
    l0_base = fit_layer0_background(target_np, depth_np)
    for f in l0_base:
        all_strokes.append(f)
        rasterize_stroke_inplace(cur_np, f)
        if on_strokes is not None:
            on_strokes([f], "Layer 0: Horizon & sky base")

    if cfg.l0_washes > 0:
        l0_w = fit_residual_round(
            target_np, cur_np, depth_np, grad_mag, focal_w,
            max_polys=cfg.l0_washes, err_thresh=0.10, min_comp_px=int(round(120 * area_scale)), k_max=6,
            eps_frac=0.010, max_verts=16, layer=0, allow_soft=True, seed=cfg.seed,
        )
        for f in l0_w:
            f["softness"] = 0.10
            all_strokes.append(f)
            rasterize_stroke_inplace(cur_np, f)
            if on_strokes is not None:
                on_strokes([f], "Layer 0: Atmospheric washes")

    rem_budget = max(16, cfg.target_strokes - len(all_strokes))
    l1_coarse_budget = max(8, int(round(rem_budget * cfg.l1_coarse_ratio)))
    l1_resid_budget = max(8, int(round(rem_budget * cfg.l1_resid_ratio)))

    # 2. Layer 1A: Multi-scale bilateral/LAB connected regions (back-to-front)
    ordered_regions = extract_multiscale_regions(
        target_np, depth_np, focal_w, max_regions=l1_coarse_budget, seed=cfg.seed
    )
    n_l1a = 0
    for _, _, _, m in ordered_regions:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        f = mask_to_fill(
            m, target_np, grad_mag, layer=1,
            eps_frac=cfg.eps_frac_coarse, max_verts=cfg.max_verts_coarse, allow_soft=True,
        )
        if f is None:
            continue
        ys, xs = np.where(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        old_patch = cur_np[y0:y1, x0:x1].copy()
        old_mse = float(np.mean((target_np[y0:y1, x0:x1] - old_patch) ** 2))
        rasterize_stroke_inplace(cur_np, f)
        new_mse = float(np.mean((target_np[y0:y1, x0:x1] - cur_np[y0:y1, x0:x1]) ** 2))
        if new_mse < old_mse * 0.99:
            all_strokes.append(f)
            n_l1a += 1
            if on_strokes is not None:
                on_strokes([f], "Layer 1A: Main shapes & silhouettes")
        else:
            cur_np[y0:y1, x0:x1] = old_patch

    # 3. Layer 1B-D: 4-round crisp focal residual polygons down to micro features (eyes, glints)
    n_l1r = 0
    round_specs = [
        (0.095, max(12, int(round(18 * area_scale))), 12),
        (0.065, max(8, int(round(10 * area_scale))), 14),
        (0.045, max(5, int(round(6 * area_scale))), 16),
        (0.032, max(3, int(round(3.5 * area_scale))), 18),
    ][: max(1, cfg.resid_rounds)]
    per_round = max(4, l1_resid_budget // len(round_specs))
    for r_idx, (eth, mpx, kmax) in enumerate(round_specs):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        left_r = l1_resid_budget - n_l1r
        if left_r <= 0:
            break
        fills = fit_residual_round(
            target_np, cur_np, depth_np, grad_mag, focal_w,
            max_polys=min(per_round, left_r), err_thresh=eth, min_comp_px=mpx, k_max=kmax,
            eps_frac=cfg.eps_frac_resid, max_verts=cfg.max_verts_resid,
            layer=1, allow_soft=False, seed=cfg.seed + r_idx + 1,
        )
        for f in fills:
            all_strokes.append(f)
            rasterize_stroke_inplace(cur_np, f)
            n_l1r += 1
            if on_strokes is not None:
                on_strokes([f], f"Layer 1B: Focal detail pass {r_idx + 1}/{len(round_specs)}")

    # 4. Layer 2A/B/C: Painterly brushwork + ultra-fine hairline focal liner
    l2_total = max(0, cfg.target_strokes - len(all_strokes))
    l2_strokes = fit_layer2_painterly_strokes(
        target_np, cur_np, grad_mag, focal_w, max_strokes=l2_total, deadline=deadline, on_strokes=on_strokes
    )
    all_strokes.extend(l2_strokes)

    dt = time.perf_counter() - t0
    approx_mse = float(np.mean((target_np - cur_np) ** 2))
    approx_psnr = float(-10.0 * math.log10(approx_mse + 1e-12))

    doc = {
        "version": 1,
        "background": bg_hex,
        "strokes": all_strokes,
    }
    stats = {
        "time_s": round(dt, 4),
        "n_strokes": len(all_strokes),
        "n_l0": sum(1 for s in all_strokes if s.get("layer") == 0),
        "n_l1a": n_l1a,
        "n_l1r": n_l1r,
        "n_l2": len(l2_strokes),
        "approx_psnr": round(approx_psnr, 2),
    }
    return doc, stats
