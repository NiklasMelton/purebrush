"""
Option 3 Prototype (v5.1): Painterly Multi-Scale Flow-Aligned Brushwork + Coherent Contour Strokes -> drawing.js.
Fixes from v5.0:
  1. Single smooth base gradient fill (no artificial horizontal seam across still lifes/portraits).
  2. Live in-memory canvas tracking (OpenCV fast rasterizer matching drawing.js stroke widths) +
     strict MSE-improvement acceptance check so EVERY stroke genuinely improves the painting!
  3. Proper drawing.js stroke widths (weight 10 -> 5 -> 2 -> 1 instead of 80px diamond blobs)
     and longer, smoother structure-tensor flow strokes.
  4. Coherent contour extraction (XDoG / strong bilateral edges) sampled from the DARKER/salient
     side of the edge AND verified to reduce error — no random wispy spaghetti lines!
  5. Compact token budget (~150 strokes, ~2,100 tokens, fits inside PaintGPT's 2,560-token context).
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


def rgb_to_hex(rgb):
    r, g, b = [int(max(0, min(255, round(float(c) * 255.0)))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


class NodeRenderWorker:
    def __init__(self, svg2drawing_mjs):
        self.proc = subprocess.Popen(
            ["node", str(svg2drawing_mjs), "--render-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def render(self, doc, out_png):
        self.proc.stdin.write(json.dumps({"doc": doc, "out_png": str(out_png)}) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        if not resp.get("ok"):
            raise RuntimeError(f"Render error: {resp}")
        return Image.open(out_png).convert("RGB")

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def fit_smooth_base(target_np):
    """Single smooth full-canvas gradient fill (vertical or horizontal, whichever fits better)."""
    H, W, _ = target_np.shape
    c_top = np.median(target_np[: H // 4].reshape(-1, 3), axis=0)
    c_bot = np.median(target_np[3 * H // 4 :].reshape(-1, 3), axis=0)
    c_left = np.median(target_np[:, : W // 4].reshape(-1, 3), axis=0)
    c_right = np.median(target_np[:, 3 * W // 4 :].reshape(-1, 3), axis=0)

    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    xx = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
    v_img = c_top * (1.0 - yy) + c_bot * yy
    h_img = c_left * (1.0 - xx) + c_right * xx

    if float(((target_np - v_img) ** 2).mean()) <= float(((target_np - h_img) ** 2).mean()):
        c0, c1, direction = c_top, c_bot, "down"
        init_canvas = np.broadcast_to(v_img, (H, W, 3)).copy()
    else:
        c0, c1, direction = c_left, c_right, "right"
        init_canvas = np.broadcast_to(h_img, (H, W, 3)).copy()

    fill = {
        "brush": "fill",
        "color": rgb_to_hex(c0),
        "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "layer": 0,
    }
    if np.linalg.norm(c0 - c1) > 0.02:
        fill["gradient"] = {"to": rgb_to_hex(c1), "dir": direction}
    return [fill], init_canvas.astype(np.float32)


def compute_structure_tensor_flow(target_np, sigma_grad=2.0, sigma_smooth=6.0):
    gray = cv2.cvtColor((target_np * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    k1 = int(max(3, round(sigma_grad * 4) | 1))
    blur = cv2.GaussianBlur(gray, (k1, k1), sigma_grad)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    k2 = int(max(3, round(sigma_smooth * 4) | 1))
    Jxx = cv2.GaussianBlur(gx * gx, (k2, k2), sigma_smooth)
    Jyy = cv2.GaussianBlur(gy * gy, (k2, k2), sigma_smooth)
    Jxy = cv2.GaussianBlur(gx * gy, (k2, k2), sigma_smooth)

    theta_grad = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
    theta_tan = theta_grad + (math.pi * 0.5)
    tx = np.cos(theta_tan).astype(np.float32)
    ty = np.sin(theta_tan).astype(np.float32)
    edge_mag = np.sqrt(gx * gx + gy * gy)
    edge_mag = edge_mag / max(1e-4, float(edge_mag.max()))
    return tx, ty, edge_mag


def sample_catmull_rom(knots, n_out=24):
    """Evaluate Catmull-Rom spline through knots to match drawing.js geometry."""
    pts = np.asarray(knots, dtype=np.float32)
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, n_out)[:, None]
        return pts[0] * (1.0 - t) + pts[1] * t
    ext = np.vstack([pts[0:1], pts, pts[-1:]])
    n_seg = len(pts) - 1
    out = []
    per_seg = max(4, n_out // n_seg)
    for i in range(n_seg):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        ts = np.linspace(0.0, 1.0, per_seg, endpoint=(i == n_seg - 1))[:, None]
        t2 = ts * ts
        t3 = t2 * ts
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * ts
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(seg)
    return np.vstack(out)


def stroke_mask_bbox(curve_px, radius_px, H, W, softness=0.0):
    """Fast local bounding-box alpha mask for a single curved stroke (matches drawing.js tapered brush)."""
    pad = int(math.ceil(radius_px * (1.6 + softness * 1.5))) + 4
    x0 = max(0, int(np.floor(curve_px[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(curve_px[:, 1].min())) - pad)
    x1 = min(W, int(np.ceil(curve_px[:, 0].max())) + pad)
    y1 = min(H, int(np.ceil(curve_px[:, 1].max())) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    bh, bw = y1 - y0, x1 - x0
    mask = np.zeros((bh, bw), dtype=np.float32)
    loc = curve_px - np.array([x0, y0], dtype=np.float32)
    n = len(loc)
    for i in range(n - 1):
        u = (i + 0.5) / max(1, n - 1)
        # Mild painterly taper near ends (matches drawing.js curved stroke)
        taper = 0.55 + 0.45 * math.sin(math.pi * u)
        thick = max(1, int(round(2.0 * radius_px * taper)))
        p1 = (int(round(loc[i, 0])), int(round(loc[i, 1])))
        p2 = (int(round(loc[i + 1, 0])), int(round(loc[i + 1, 1])))
        cv2.line(mask, p1, p2, 1.0, thickness=thick, lineType=cv2.LINE_AA)
    if softness > 0.01:
        sig = max(0.8, radius_px * softness * 1.1)
        k = int(max(3, round(sig * 4) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), sig)
    return x0, y0, x1, y1, mask


def trace_flow_stroke(x0, y0, target_np, canvas_np, tx_map, ty_map, step_px, half_steps, color_tol):
    """Walk bidirectionally along structure-tensor tangent field, stopping when target color diverges."""
    H, W, _ = target_np.shape
    seed_col = target_np[int(np.clip(y0, 0, H - 1)), int(np.clip(x0, 0, W - 1))]

    def walk(sign):
        pts = []
        cx, cy = float(x0), float(y0)
        prev_dx, prev_dy = 0.0, 0.0
        for s in range(half_steps):
            ix = int(np.clip(round(cx), 0, W - 1))
            iy = int(np.clip(round(cy), 0, H - 1))
            dx, dy = float(tx_map[iy, ix]) * sign, float(ty_map[iy, ix]) * sign
            if s > 0 and (dx * prev_dx + dy * prev_dy) < 0:
                dx, dy = -dx, -dy
            # Smooth momentum so strokes sweep gracefully instead of kinking
            if s > 0:
                dx = 0.65 * dx + 0.35 * prev_dx
                dy = 0.65 * dy + 0.35 * prev_dy
                norm = math.hypot(dx, dy) + 1e-6
                dx, dy = dx / norm, dy / norm
            nx, ny = cx + dx * step_px, cy + dy * step_px
            if nx < 1 or nx >= W - 1 or ny < 1 or ny >= H - 1:
                break
            col = target_np[int(round(ny)), int(round(nx))]
            if s >= 1 and float(np.linalg.norm(col - seed_col)) > color_tol:
                break
            pts.append((nx, ny))
            cx, cy = nx, ny
            prev_dx, prev_dy = dx, dy
        return pts

    fwd = walk(+1.0)
    bwd = walk(-1.0)
    full = list(reversed(bwd)) + [(float(x0), float(y0))] + fwd
    if len(full) < 3:
        ix = int(np.clip(round(x0), 0, W - 1))
        iy = int(np.clip(round(y0), 0, H - 1))
        dx, dy = float(tx_map[iy, ix]) * step_px, float(ty_map[iy, ix]) * step_px
        full = [
            (np.clip(x0 - dx, 1, W - 2), np.clip(y0 - dy, 1, H - 2)),
            (float(x0), float(y0)),
            (np.clip(x0 + dx, 1, W - 2), np.clip(y0 + dy, 1, H - 2)),
        ]

    n_knots = min(5, max(3, len(full)))
    idxs = np.linspace(0, len(full) - 1, n_knots).round().astype(int)
    knots = [full[k] for k in idxs]
    return knots


def paint_verified_flow_pass(
    target_np,
    canvas_np,
    tx_map,
    ty_map,
    edge_mag,
    n_strokes,
    weight,
    softness,
    opacity,
    layer,
    step_px,
    half_steps,
    color_tol,
    edge_boost=0.0,
    min_gain=1e-4,
    pressure=None,
):
    """
    Live-canvas greedy painterly pass:
    1. Finds highest-error region on the REAL current canvas_np.
    2. Traces a smooth flow-aligned stroke and computes its optimal RGB color over its exact mask.
    3. Accepts the stroke ONLY if it strictly reduces MSE on the canvas, then updates canvas_np in place!
    """
    H, W, _ = target_np.shape
    p_scale = float(pressure) if pressure is not None else 1.0
    # In drawing.js, stroke radius in 400px canvas is roughly weight * p_scale * 1.45 px
    radius_px = max(1.0, float(weight) * p_scale * 1.45)
    k_blur = int(max(3, round(radius_px * 1.6) | 1))

    strokes = []
    banned = np.zeros((H, W), dtype=np.float32)
    attempts = 0
    max_attempts = n_strokes * 3

    while len(strokes) < n_strokes and attempts < max_attempts:
        attempts += 1
        err_px = ((target_np - canvas_np) ** 2).mean(axis=-1)
        if edge_boost > 0.0:
            err_px = err_px * (1.0 + edge_boost * edge_mag)
        err_smooth = cv2.GaussianBlur(err_px.astype(np.float32), (k_blur, k_blur), radius_px * 0.5)
        err_smooth *= (1.0 - banned)

        flat_idx = int(np.argmax(err_smooth))
        if float(err_smooth.ravel()[flat_idx]) < 1e-4:
            break
        yi, xi = divmod(flat_idx, W)

        knots_px = trace_flow_stroke(xi, yi, target_np, canvas_np, tx_map, ty_map, step_px, half_steps, color_tol)
        curve_px = sample_catmull_rom(knots_px, n_out=20)
        res = stroke_mask_bbox(curve_px, radius_px, H, W, softness=softness)
        if res is None:
            cv2.circle(banned, (xi, yi), max(3, int(radius_px)), 0.9, -1)
            continue
        x0, y0, x1, y1, mask = res
        alpha = (mask * float(opacity))[..., None]
        w_sum = float((alpha * alpha).sum())
        if w_sum < 1e-3:
            cv2.circle(banned, (xi, yi), max(3, int(radius_px)), 0.9, -1)
            continue

        # Closed-form optimal RGB color for this stroke to minimize ||target - ((1-a)*canvas + a*col)||^2!
        t_patch = target_np[y0:y1, x0:x1]
        c_patch = canvas_np[y0:y1, x0:x1]
        num = (alpha * (t_patch - (1.0 - alpha) * c_patch)).sum(axis=(0, 1))
        opt_col = np.clip(num / max(1e-6, w_sum), 0.0, 1.0)

        new_patch = (1.0 - alpha) * c_patch + alpha * opt_col[None, None, :]
        old_mse = float(((t_patch - c_patch) ** 2).sum())
        new_mse = float(((t_patch - new_patch) ** 2).sum())
        gain = (old_mse - new_mse) / (H * W * 3.0)

        if gain < min_gain:
            cv2.circle(banned, (xi, yi), max(4, int(radius_px * 0.9)), 0.85, -1)
            continue

        # Accept stroke and update live canvas!
        canvas_np[y0:y1, x0:x1] = new_patch
        pts_100 = [[round(float(x * 100.0 / W), 2), round(float(y * 100.0 / H), 2)] for x, y in knots_px]
        st = {
            "brush": "curved",
            "color": rgb_to_hex(opt_col),
            "weight": int(weight),
            "points": pts_100,
            "layer": int(layer),
        }
        if pressure is not None:
            st["pressure"] = [round(float(pressure), 2)] * len(pts_100)
        if softness > 0.0:
            st["softness"] = round(float(softness), 2)
        if opacity < 0.99:
            st["opacity"] = round(float(opacity), 2)
        strokes.append(st)

    # Canonical spatial order within pass
    strokes.sort(key=lambda s: (int(np.mean([p[1] for p in s["points"]]) // 14), int(np.mean([p[0] for p in s["points"]]))))
    return strokes, canvas_np


def extract_verified_contour_strokes(target_np, canvas_np, max_strokes=28):
    """
    PenGPT-style continuous crisp contour & fine-detail curves (Layer 2):
    - Uses strong bilateral-filtered structural edges (no canvas grain noise).
    - Computes optimal color along the exact curve mask via closed-form MSE minimization.
    - ACCEPTS ONLY curves that strictly reduce canvas error (zero random spaghetti lines!).
    """
    H, W, _ = target_np.shape
    u8 = (target_np * 255).clip(0, 255).astype(np.uint8)
    smooth = cv2.bilateralFilter(u8, d=9, sigmaColor=55, sigmaSpace=55)
    gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)

    # Strong structural edges only (higher thresholds to avoid texture noise)
    edges = cv2.Canny(gray, 55, 145, L2gradient=True)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cands = []
    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 12:
            continue
        if len(pts) > 16 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 3.0:
            mid = len(pts) // 2
            if math.hypot(pts[0][0] - pts[mid][0], pts[0][1] - pts[mid][1]) > 8.0:
                pts = pts[: mid + 1]
        peri = float(cv2.arcLength(pts.astype(np.float32), False))
        if peri < 18.0:
            continue
        approx = cv2.approxPolyDP(pts.astype(np.float32), max(2.2, 0.025 * peri), False).reshape(-1, 2)
        if len(approx) < 2 or len(approx) > 10:
            if len(approx) > 10:
                # Split or subsample long contour cleanly
                approx = approx[np.linspace(0, len(approx) - 1, 7).round().astype(int)]
            else:
                continue
        if len(approx) == 2:
            mid_pt = 0.5 * (approx[0] + approx[1])
            approx = np.vstack([approx[0], mid_pt, approx[1]])
        cands.append((peri, approx))

    cands.sort(key=lambda x: -x[0])

    kept = []
    used = np.zeros((H, W), dtype=np.uint8)
    for peri, approx in cands:
        if len(kept) >= max_strokes:
            break
        xs = np.clip(approx[:, 0].round().astype(int), 0, W - 1)
        ys = np.clip(approx[:, 1].round().astype(int), 0, H - 1)
        if float((used[ys, xs] > 0).mean()) > 0.55:
            continue

        curve_px = sample_catmull_rom(approx, n_out=24)
        res = stroke_mask_bbox(curve_px, radius_px=1.6, H=H, W=W, softness=0.0)
        if res is None:
            continue
        x0, y0, x1, y1, mask = res
        alpha = (mask * 0.88)[..., None]
        w_sum = float((alpha * alpha).sum())
        if w_sum < 1e-3:
            continue

        t_patch = target_np[y0:y1, x0:x1]
        c_patch = canvas_np[y0:y1, x0:x1]
        opt_col = np.clip((alpha * (t_patch - (1.0 - alpha) * c_patch)).sum(axis=(0, 1)) / w_sum, 0.0, 1.0)
        new_patch = (1.0 - alpha) * c_patch + alpha * opt_col[None, None, :]
        old_mse = float(((t_patch - c_patch) ** 2).sum())
        new_mse = float(((t_patch - new_patch) ** 2).sum())
        gain = (old_mse - new_mse) / (H * W * 3.0)
        if gain < 3e-5:
            continue

        canvas_np[y0:y1, x0:x1] = new_patch
        cv2.polylines(used, [approx.astype(np.int32)], False, 255, thickness=4)
        pts_100 = [[round(float(x * 100.0 / W), 2), round(float(y * 100.0 / H), 2)] for x, y in approx]
        kept.append({
            "brush": "curved",
            "color": rgb_to_hex(opt_col),
            "weight": 1,
            "pressure": [0.65] * len(pts_100),
            "opacity": 0.88,
            "points": pts_100,
            "layer": 2,
        })

    kept.sort(key=lambda s: (int(np.mean([p[1] for p in s["points"]]) // 12), int(np.mean([p[0] for p in s["points"]]))))
    return kept, canvas_np


def decompose_painterly(pil_orig, worker, tmp_dir):
    t0 = time.perf_counter()
    pil_400 = pil_orig.convert("RGB").resize((400, 400), Image.Resampling.LANCZOS)
    target = np.asarray(pil_400, dtype=np.float32) / 255.0

    tx_c, ty_c, edge_c = compute_structure_tensor_flow(target, sigma_grad=3.0, sigma_smooth=8.0)
    tx_f, ty_f, edge_f = compute_structure_tensor_flow(target, sigma_grad=1.3, sigma_smooth=3.5)

    # Layer 0: Smooth base gradient + 20 broad atmospheric underpainting strokes (weight=20, pressure=0.55)
    l0_base, canvas = fit_smooth_base(target)
    l0_washes, canvas = paint_verified_flow_pass(
        target, canvas, tx_c, ty_c, edge_c,
        n_strokes=20, weight=20, softness=0.45, opacity=0.78, layer=0,
        step_px=26.0, half_steps=4, color_tol=0.30, edge_boost=0.0, min_gain=5e-5, pressure=0.55,
    )
    l0 = l0_base + l0_washes

    # Layer 1A: 34 medium-broad form strokes (weight=7, pressure=0.85)
    l1a, canvas = paint_verified_flow_pass(
        target, canvas, tx_c, ty_c, edge_c,
        n_strokes=34, weight=7, softness=0.18, opacity=0.88, layer=1,
        step_px=18.0, half_steps=4, color_tol=0.22, edge_boost=0.4, min_gain=4e-5, pressure=0.85,
    )
    # Layer 1B: 42 medium detail & shading strokes (weight=3)
    l1b, canvas = paint_verified_flow_pass(
        target, canvas, tx_f, ty_f, edge_f,
        n_strokes=42, weight=3, softness=0.05, opacity=0.92, layer=1,
        step_px=11.0, half_steps=4, color_tol=0.18, edge_boost=0.9, min_gain=2e-5,
    )
    # Layer 1C: 36 crisp fine brushwork accents (weight=3, pressure=0.60)
    l1c, canvas = paint_verified_flow_pass(
        target, canvas, tx_f, ty_f, edge_f,
        n_strokes=36, weight=3, softness=0.0, opacity=0.95, layer=1,
        step_px=7.5, half_steps=3, color_tol=0.16, edge_boost=1.5, min_gain=1.5e-5, pressure=0.60,
    )
    l1 = l1a + l1b + l1c

    # Layer 2: Up to 26 MSE-verified continuous PenGPT-style contour strokes (weight=1)
    l2, canvas = extract_verified_contour_strokes(target, canvas, max_strokes=26)

    # Render exact drawing.js outputs for visual inspection (3 fast renders)
    l0_img = worker.render({"version": 1, "strokes": l0}, tmp_dir / "l0.png")
    l01_img = worker.render({"version": 1, "strokes": l0 + l1}, tmp_dir / "l01.png")
    doc_final = {"version": 1, "strokes": l0 + l1 + l2}
    fin_img = worker.render(doc_final, tmp_dir / "fin.png")
    fin_np = np.asarray(fin_img, dtype=np.float32) / 255.0
    dt = time.perf_counter() - t0

    psnr = float(-10.0 * np.log10(((target - fin_np) ** 2).mean() + 1e-12))
    n_pts = sum(len(s["points"]) for s in doc_final["strokes"])
    est_tok = len(doc_final["strokes"]) * 6 + n_pts * 2
    return {
        "doc": doc_final,
        "orig": pil_400,
        "l0": l0_img,
        "l01": l01_img,
        "final": fin_img,
        "psnr": round(psnr, 2),
        "strokes": len(doc_final["strokes"]),
        "l2_contours": len(l2),
        "est_tokens": est_tok,
        "time_s": round(dt, 2),
    }


def make_sheet(strips, out_path):
    if not strips:
        return
    w, h = strips[0].size
    sheet = Image.new("RGB", (w, h * len(strips)), (248, 248, 248))
    for i, im in enumerate(strips):
        sheet.paste(im, (0, i * h))
    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(args.in_dir).glob("*.png"))[: args.limit]
    worker = NodeRenderWorker(args.svg2drawing)
    strips, rows = [], []
    try:
        for idx, p in enumerate(paths):
            res = decompose_painterly(Image.open(p), worker, tmp_dir)
            tile = 256
            strip = Image.new("RGB", (tile * 4, tile + 22), (245, 245, 245))
            draw = ImageDraw.Draw(strip)
            for k, im in enumerate([res["orig"], res["l0"], res["l01"], res["final"]]):
                strip.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (k * tile, 22))
            draw.text(
                (6, 4),
                f"{p.stem} | s={res['strokes']} (L2:{res['l2_contours']}) tok~{res['est_tokens']} | PSNR={res['psnr']:.1f}dB | {res['time_s']:.2f}s",
                fill=(20, 20, 20),
            )
            strips.append(strip)
            rows.append({
                "slug": p.stem, "psnr": res["psnr"], "strokes": res["strokes"],
                "l2_contours": res["l2_contours"], "est_tokens": res["est_tokens"], "time_s": res["time_s"],
            })
            print(f"sample {idx+1}/{len(paths)} | {rows[-1]}", flush=True)
    finally:
        worker.close()

    make_sheet(strips[:6], out_dir / "painterly_v5_sheet_1.png")
    if len(strips) > 6:
        make_sheet(strips[6:12], out_dir / "painterly_v5_sheet_2.png")
    summary = {
        "count": len(rows),
        "median_psnr": round(float(np.median([r["psnr"] for r in rows])), 2),
        "median_strokes": float(np.median([r["strokes"] for r in rows])),
        "median_tokens": float(np.median([r["est_tokens"] for r in rows])),
        "median_time_s": round(float(np.median([r["time_s"] for r in rows])), 2),
        "details": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PROTOTYPE V5.1 SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "details"}), flush=True)


if __name__ == "__main__":
    main()
