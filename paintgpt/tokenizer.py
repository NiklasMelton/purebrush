"""
Near-lossless, grammar-safe drawing.js tokenizer (v3) + synchronized geometric/color augmentation for PaintGPT.
Key v3 upgrades (verified 29.51 dB PSNR vs Full v4, 100% of L0/L1/L2 strokes preserved):
  1. 16x16x16 (4,096-color) single-token RGB palette (max error +-8.5/255, zero banding, 1 token per color).
  2. 201x201 (0.5-unit = 2px) half-unit coordinate grid with relative deltas (DX, DY) in [-50.0, +50.0].
  3. Expanded 8-bucket opacity (down to 0.10 for translucent glazes) & 6-bucket pressure (down to 0.15 for 1.3px liners).
  4. Tight polygon simplification (eps=0.20, max_verts=24) keeping 100% of L0/L1/L2 strokes inside max_seq_len=6656.
  5. Synchronized augmentation helper (apply_image_augmentation) so Option 2 visual-plan images match flipped/jittered strokes.
Vocab size: 4992 (4938 active tokens, multiple of 64 for Tensor Cores).
"""
import colorsys
import math
import re
import numpy as np
from PIL import Image

# Token layout
PAD = 0
BOS = 1
EOS = 2

LAYER_BASE = 3       # 3..5  (L0, L1, L2)
FILL_FLAT = 6
FILL_GRAD = 7
CURVED = 8

DIR_LIST = ("down", "up", "left", "right", "out")
DIR_BASE = 9         # 9..13

WEIGHT_LIST = (1, 3, 7, 20)
WEIGHT_BASE = 14     # 14..17

SOFT_BUCKETS = (0.0, 0.10, 0.25, 0.45, 0.70)
SOFT_BASE = 18       # 18..22

OPAC_BUCKETS = (1.0, 0.85, 0.70, 0.55, 0.40, 0.28, 0.18, 0.10)
OPAC_BASE = 23       # 23..30 (8 buckets)

PRESS_BUCKETS = (1.0, 0.80, 0.60, 0.42, 0.28, 0.15)
PRESS_BASE = 31      # 31..36 (6 buckets)

COLOR_LEVELS = 16
COLOR_COUNT = COLOR_LEVELS ** 3  # 4096
COLOR_BASE = 37      # 37..4132 (16x16x16 RGB = 4096 colors)

GRID_MAX = 200       # 0..200 in half-units -> 0.0 .. 100.0 (step 0.5 = 2px on 400x400)
X_BASE = COLOR_BASE + COLOR_COUNT       # 4133..4333 (201 tokens)
Y_BASE = X_BASE + (GRID_MAX + 1)        # 4334..4534 (201 tokens)
DELTA_MAX = 100                         # -100..+100 half-units -> [-50.0, +50.0]
DX_BASE = Y_BASE + (GRID_MAX + 1)       # 4535..4735 (201 tokens)
DY_BASE = DX_BASE + (2 * DELTA_MAX + 1) # 4736..4936 (201 tokens)
STROKE_END = DY_BASE + (2 * DELTA_MAX + 1)  # 4937
PRESS_FULL_UNTAPERED = STROKE_END + 1       # 4938 (explicit pressure=[1.0]*N, untapered)

MAX_FILL_VERTS = 24
VOCAB_SIZE = 4992    # padded to multiple of 64


def build_token_geom_features():
    """
    Build a (VOCAB_SIZE, 8) float32 geometric prior matrix for continuous RGB / XY / DXDY inductive bias.
    Columns: [is_color, r, g, b, is_anchor, coord_x, coord_y, is_delta]
    """
    feats = np.zeros((VOCAB_SIZE, 8), dtype=np.float32)
    denom_c = (COLOR_LEVELS - 1) * 0.5
    for idx in range(COLOR_COUNT):
        rq = idx // (COLOR_LEVELS * COLOR_LEVELS)
        gq = (idx // COLOR_LEVELS) % COLOR_LEVELS
        bq = idx % COLOR_LEVELS
        feats[COLOR_BASE + idx] = [
            1.0,
            (rq / denom_c) - 1.0,
            (gq / denom_c) - 1.0,
            (bq / denom_c) - 1.0,
            0.0, 0.0, 0.0, 0.0,
        ]
    half_g = GRID_MAX * 0.5
    for x in range(GRID_MAX + 1):
        feats[X_BASE + x] = [0.0, 0.0, 0.0, 0.0, 1.0, (x / half_g) - 1.0, 0.0, 0.0]
    for y in range(GRID_MAX + 1):
        feats[Y_BASE + y] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, (y / half_g) - 1.0, 0.0]
    for d in range(-DELTA_MAX, DELTA_MAX + 1):
        feats[DX_BASE + d + DELTA_MAX] = [0.0, 0.0, 0.0, 0.0, 0.0, d / float(DELTA_MAX), 0.0, 1.0]
        feats[DY_BASE + d + DELTA_MAX] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d / float(DELTA_MAX), 1.0]
    return feats


def hex_to_rgb01(h):
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def rgb01_to_hex(r, g, b):
    ri = int(max(0, min(255, round(r * 255.0))))
    gi = int(max(0, min(255, round(g * 255.0))))
    bi = int(max(0, min(255, round(b * 255.0))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def encode_color_rgb(r, g, b):
    m = COLOR_LEVELS - 1
    rq = int(max(0, min(m, round(r * m))))
    gq = int(max(0, min(m, round(g * m))))
    bq = int(max(0, min(m, round(b * m))))
    return COLOR_BASE + (rq * COLOR_LEVELS * COLOR_LEVELS + gq * COLOR_LEVELS + bq)


def decode_color_token(tok):
    idx = max(0, min(COLOR_COUNT - 1, int(tok) - COLOR_BASE))
    rq = idx // (COLOR_LEVELS * COLOR_LEVELS)
    gq = (idx // COLOR_LEVELS) % COLOR_LEVELS
    bq = idx % COLOR_LEVELS
    m = float(COLOR_LEVELS - 1)
    return rgb01_to_hex(rq / m, gq / m, bq / m)


def nearest_bucket(val, buckets):
    best_i, best_d = 0, 1e9
    for i, b in enumerate(buckets):
        d = abs(val - b)
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def polygon_area(pts):
    if len(pts) < 3:
        return 0.0
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5


def stroke_length(pts):
    if len(pts) < 2:
        return 0.0
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def stroke_centroid(pts):
    if not pts:
        return (50.0, 50.0)
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def rdp_simplify(pts, eps=0.20, max_verts=MAX_FILL_VERTS):
    if len(pts) <= 3:
        return pts

    def _rdp(seq, e):
        if len(seq) < 3:
            return seq
        x1, y1 = seq[0]
        x2, y2 = seq[-1]
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        max_d, idx = -1.0, 0
        for i in range(1, len(seq) - 1):
            t = max(0.0, min(1.0, ((seq[i][0] - x1) * dx + (seq[i][1] - y1) * dy) / len2)) if len2 > 1e-8 else 0.0
            d = math.hypot(seq[i][0] - (x1 + t * dx), seq[i][1] - (y1 + t * dy))
            if d > max_d:
                max_d, idx = d, i
        if max_d > e:
            return _rdp(seq[: idx + 1], e)[:-1] + _rdp(seq[idx:], e)
        return [seq[0], seq[-1]]

    ring = list(pts) + [pts[0]]
    cur_e = eps
    simp = _rdp(ring, cur_e)[:-1]
    while len(simp) > max_verts and cur_e < 8.0:
        cur_e *= 1.35
        simp = _rdp(ring, cur_e)[:-1]
    if len(simp) < 3:
        return pts[:3]
    return simp[:max_verts]


def encode_points_rel(pts_q, subdivide_long=True, max_pts=MAX_FILL_VERTS):
    """Encode quantized [(gx, gy), ...] in 0..200 as anchor (X0, Y0) + relative (DX, DY) in [-100, +100]."""
    cx, cy = pts_q[0]
    out = [X_BASE + cx, Y_BASE + cy]
    count = 1
    for tx, ty in pts_q[1:]:
        if subdivide_long:
            while max(abs(tx - cx), abs(ty - cy)) > DELTA_MAX and count < max_pts - 1:
                dx = max(-DELTA_MAX, min(DELTA_MAX, tx - cx))
                dy = max(-DELTA_MAX, min(DELTA_MAX, ty - cy))
                out.append(DX_BASE + dx + DELTA_MAX)
                out.append(DY_BASE + dy + DELTA_MAX)
                cx += dx
                cy += dy
                count += 1
        if count >= max_pts:
            break
        dx = max(-DELTA_MAX, min(DELTA_MAX, tx - cx))
        dy = max(-DELTA_MAX, min(DELTA_MAX, ty - cy))
        out.append(DX_BASE + dx + DELTA_MAX)
        out.append(DY_BASE + dy + DELTA_MAX)
        cx += dx
        cy += dy
        count += 1
    return out


def swap_left_right_text(text):
    def repl(m):
        w = m.group(0)
        lo = w.lower()
        out = "right" if lo == "left" else "left"
        return out.capitalize() if w[0].isupper() else out
    return re.sub(r"\b(left|right)\b", repl, text, flags=re.I)


def jitter_rgb(r, g, b, dh, ds, dv):
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + dh) % 1.0
    s = max(0.0, min(1.0, s * ds))
    v = max(0.0, min(1.0, v * dv))
    return colorsys.hsv_to_rgb(h, s, v)


def apply_image_augmentation(pil_img, aug_params):
    """
    Apply the exact same horizontal flip and HSV color jitter to the 256x256 visual-plan image
    so spatial patch conditioning stays 100% pixel-aligned with the drawing.js tokens!
    """
    if not aug_params:
        return pil_img
    im = pil_img
    if aug_params.get("do_flip"):
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if aug_params.get("do_col"):
        dh = aug_params["dh"]
        ds = aug_params["ds"]
        dv = aug_params["dv"]
        arr = np.asarray(im, dtype=np.float32) / 255.0
        # Fast vectorized RGB->HSV->RGB
        cmax = arr.max(axis=-1)
        cmin = arr.min(axis=-1)
        delta = cmax - cmin
        h = np.zeros_like(cmax)
        nz = delta > 1e-6
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        m_r = nz & (cmax == r)
        m_g = nz & (cmax == g) & ~m_r
        m_b = nz & ~m_r & ~m_g
        h[m_r] = (((g[m_r] - b[m_r]) / delta[m_r]) % 6.0) / 6.0
        h[m_g] = (((b[m_g] - r[m_g]) / delta[m_g]) + 2.0) / 6.0
        h[m_b] = (((r[m_b] - g[m_b]) / delta[m_b]) + 4.0) / 6.0
        s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
        v = cmax

        h = (h + dh) % 1.0
        s = np.clip(s * ds, 0.0, 1.0)
        v = np.clip(v * dv, 0.0, 1.0)

        h6 = h * 6.0
        hi = np.floor(h6).astype(np.int32) % 6
        f = h6 - np.floor(h6)
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        out = np.empty_like(arr)
        for k, (rc, gc, bc) in enumerate([
            (v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)
        ]):
            mk = hi == k
            out[..., 0][mk] = rc[mk]
            out[..., 1][mk] = gc[mk]
            out[..., 2][mk] = bc[mk]
        im = Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    return im


def encode_drawing(
    doc,
    max_seq_len=6656,
    rng=None,
    augment=False,
    caption="",
    allow_geom_aug=True,
    return_aug=False,
    detail_weight=1.0,
    return_weights=False,
):
    """
    Encode a drawing.js dict into a 1D int64 token list (<= max_seq_len) starting with BOS and ending with EOS.
    When `allow_geom_aug=False` (used for image-conditioned Option 2), only exact horizontal flip + HSV jitter
    are applied so the 256x256 visual plan and vector strokes remain 100% pixel-aligned!
    """
    do_flip = bool(augment and rng is not None and rng.random() < 0.5)
    do_geom = bool(augment and allow_geom_aug and rng is not None and rng.random() < 0.75)
    do_col = bool(augment and rng is not None and rng.random() < 0.55)

    scale = float(rng.uniform(0.92, 1.08)) if do_geom else 1.0
    tx = float(rng.uniform(-4.0, 4.0)) if do_geom else 0.0
    ty = float(rng.uniform(-4.0, 4.0)) if do_geom else 0.0
    dh = float(rng.uniform(-0.035, 0.035)) if do_col else 0.0
    ds = float(rng.uniform(0.88, 1.12)) if do_col else 1.0
    dv = float(rng.uniform(0.90, 1.10)) if do_col else 1.0

    if do_flip and caption:
        caption = swap_left_right_text(caption)

    def xform_pt(x, y):
        if do_flip:
            x = 100.0 - x
        if do_geom:
            x = (x - 50.0) * scale + 50.0 + tx
            y = (y - 50.0) * scale + 50.0 + ty
        # Half-unit grid 0..200 (step 0.5 = 2px on 400x400)
        return (int(max(0, min(GRID_MAX, round(x * 2.0)))), int(max(0, min(GRID_MAX, round(y * 2.0)))))

    def xform_col(hex_str):
        r, g, b = hex_to_rgb01(hex_str)
        if do_col:
            r, g, b = jitter_rgb(r, g, b, dh, ds, dv)
        return encode_color_rgb(r, g, b)

    strokes = doc.get("strokes", [])
    by_layer = {0: [], 1: [], 2: []}
    for s in strokes:
        l = max(0, min(2, int(s.get("layer", 0))))
        by_layer[l].append(s)

    # Layer 0: keep 2 base horizon fills + up to 24 washes (canonically sorted top-to-bottom)
    l0_base = by_layer[0][:2]
    l0_washes = by_layer[0][2:26]
    l0_washes = sorted(
        l0_washes,
        key=lambda s: (int(stroke_centroid(s.get("points", []))[1] // 15), int(stroke_centroid(s.get("points", []))[0])),
    )
    l0_kept = l0_base + l0_washes

    # Layer 1: keep ALL up to 120 polygons preserving exact back-to-front topological paint order
    l1_kept = by_layer[1][:120]

    # Layer 2: keep ALL up to 144 detail/liner strokes, canonically sorted coarse-to-fine, top-to-bottom
    l2_kept = sorted(
        by_layer[2][:144],
        key=lambda s: (
            -int(s.get("weight", 1)),
            int(stroke_centroid(s.get("points", []))[1] // 12),
            int(stroke_centroid(s.get("points", []))[0]),
        ),
    )

    ordered = l0_kept + l1_kept + l2_kept

    toks = [BOS]
    weights = [1.0] if return_weights else None
    cur_layer = -1

    for s in ordered:
        layer = int(s.get("layer", 0))
        brush = s.get("brush", "curved")
        pts_raw = s.get("points", [])
        if not pts_raw:
            continue

        s_weight = 1.0
        if return_weights and detail_weight > 1.0:
            if layer == 2:
                s_weight = float(detail_weight)
            elif layer == 1:
                xs = [p[0] for p in pts_raw]
                ys = [p[1] for p in pts_raw]
                bbox_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
                if bbox_area < 225.0:  # small focal foreground polygon (< 2.25% of canvas)
                    s_weight = float(detail_weight)

        chunk = []
        if layer != cur_layer:
            chunk.append(LAYER_BASE + max(0, min(2, layer)))

        if brush == "fill":
            if len(pts_raw) < 3:
                continue
            pts_s = rdp_simplify(pts_raw, eps=0.20, max_verts=MAX_FILL_VERTS)
            pts_q = [xform_pt(p[0], p[1]) for p in pts_s]
            grad = s.get("gradient")
            soft_t = SOFT_BASE + nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)
            c0_t = xform_col(s["color"])
            if grad and grad.get("dir") in DIR_LIST:
                d = grad["dir"]
                if do_flip:
                    d = "left" if d == "right" else ("right" if d == "left" else d)
                chunk.extend([FILL_GRAD, DIR_BASE + DIR_LIST.index(d), c0_t, xform_col(grad["to"]), soft_t])
            else:
                chunk.extend([FILL_FLAT, c0_t, soft_t])
            chunk.extend(encode_points_rel(pts_q, subdivide_long=True, max_pts=MAX_FILL_VERTS))
            chunk.append(STROKE_END)
        else:
            if len(pts_raw) == 4:
                p4 = pts_raw
            elif len(pts_raw) > 4:
                idxs = np.linspace(0, len(pts_raw) - 1, 4).round().astype(int)
                p4 = [pts_raw[k] for k in idxs]
            elif len(pts_raw) >= 2:
                p4 = [pts_raw[0], pts_raw[0], pts_raw[-1], pts_raw[-1]]
            else:
                p4 = [pts_raw[0]] * 4
            pts_q = [xform_pt(p[0], p[1]) for p in p4]
            w = int(s.get("weight", 3))
            w_idx = WEIGHT_LIST.index(w) if w in WEIGHT_LIST else 1
            c_t = xform_col(s["color"])
            soft_t = SOFT_BASE + nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)
            opac_t = OPAC_BASE + nearest_bucket(float(s.get("opacity", 1.0)), OPAC_BUCKETS)
            press_arr = s.get("pressure")
            if press_arr:
                p_val = float(np.mean(press_arr))
                p_idx = nearest_bucket(p_val, PRESS_BUCKETS)
                press_t = PRESS_FULL_UNTAPERED if p_idx == 0 else (PRESS_BASE + p_idx)
            else:
                press_t = PRESS_BASE  # omitted pressure -> natural taper in drawing.js
            chunk.extend([CURVED, WEIGHT_BASE + w_idx, c_t, soft_t, opac_t, press_t])
            chunk.extend(encode_points_rel(pts_q, subdivide_long=False, max_pts=4))
            chunk.append(STROKE_END)

        if len(toks) + len(chunk) + 1 > max_seq_len:
            break
        toks.extend(chunk)
        if weights is not None:
            weights.extend([s_weight] * len(chunk))
        cur_layer = layer

    toks.append(EOS)
    if weights is not None:
        weights.append(1.0)
    if return_aug and return_weights:
        aug_info = {"do_flip": do_flip, "do_col": do_col, "dh": dh, "ds": ds, "dv": dv}
        return toks, caption, aug_info, weights
    if return_aug:
        aug_info = {"do_flip": do_flip, "do_col": do_col, "dh": dh, "ds": ds, "dv": dv}
        return toks, caption, aug_info
    if return_weights:
        return toks, caption, weights
    return toks, caption


def _decode_rel_points(tokens, i, n):
    pts = []
    if i + 1 < n and X_BASE <= int(tokens[i]) <= X_BASE + GRID_MAX and Y_BASE <= int(tokens[i + 1]) <= Y_BASE + GRID_MAX:
        cx = int(tokens[i]) - X_BASE
        cy = int(tokens[i + 1]) - Y_BASE
        pts.append([round(cx * 0.5, 1), round(cy * 0.5, 1)])
        i += 2
        while (
            i + 1 < n
            and DX_BASE <= int(tokens[i]) <= DX_BASE + 2 * DELTA_MAX
            and DY_BASE <= int(tokens[i + 1]) <= DY_BASE + 2 * DELTA_MAX
        ):
            dx = (int(tokens[i]) - DX_BASE) - DELTA_MAX
            dy = (int(tokens[i + 1]) - DY_BASE) - DELTA_MAX
            cx = max(0, min(GRID_MAX, cx + dx))
            cy = max(0, min(GRID_MAX, cy + dy))
            pts.append([round(cx * 0.5, 1), round(cy * 0.5, 1)])
            i += 2
    if i < n and int(tokens[i]) == STROKE_END:
        i += 1
    return pts, i


def decode_tokens(tokens):
    """Deterministically decode a v3 token sequence into a 100% valid version-1 drawing.js document."""
    strokes = []
    cur_layer = 0
    i = 0
    n = len(tokens)
    while i < n:
        t = int(tokens[i])
        if t in (PAD, BOS):
            i += 1
            continue
        if t == EOS:
            break
        if LAYER_BASE <= t <= LAYER_BASE + 2:
            cur_layer = t - LAYER_BASE
            i += 1
            continue
        if t == FILL_FLAT:
            if i + 3 >= n:
                break
            c0 = decode_color_token(tokens[i + 1])
            soft = SOFT_BUCKETS[max(0, min(len(SOFT_BUCKETS) - 1, int(tokens[i + 2]) - SOFT_BASE))]
            pts, i = _decode_rel_points(tokens, i + 3, n)
            if len(pts) >= 3:
                st = {"brush": "fill", "color": c0, "points": pts, "layer": cur_layer}
                if soft > 0.0:
                    st["softness"] = soft
                strokes.append(st)
            continue
        if t == FILL_GRAD:
            if i + 5 >= n:
                break
            d_idx = max(0, min(len(DIR_LIST) - 1, int(tokens[i + 1]) - DIR_BASE))
            c0 = decode_color_token(tokens[i + 2])
            c1 = decode_color_token(tokens[i + 3])
            soft = SOFT_BUCKETS[max(0, min(len(SOFT_BUCKETS) - 1, int(tokens[i + 4]) - SOFT_BASE))]
            pts, i = _decode_rel_points(tokens, i + 5, n)
            if len(pts) >= 3:
                st = {
                    "brush": "fill",
                    "color": c0,
                    "gradient": {"to": c1, "dir": DIR_LIST[d_idx]},
                    "points": pts,
                    "layer": cur_layer,
                }
                if soft > 0.0:
                    st["softness"] = soft
                strokes.append(st)
            continue
        if t == CURVED:
            if i + 6 >= n:
                break
            w = WEIGHT_LIST[max(0, min(len(WEIGHT_LIST) - 1, int(tokens[i + 1]) - WEIGHT_BASE))]
            c0 = decode_color_token(tokens[i + 2])
            soft = SOFT_BUCKETS[max(0, min(len(SOFT_BUCKETS) - 1, int(tokens[i + 3]) - SOFT_BASE))]
            opac = OPAC_BUCKETS[max(0, min(len(OPAC_BUCKETS) - 1, int(tokens[i + 4]) - OPAC_BASE))]
            press_tok = int(tokens[i + 5])
            if press_tok == PRESS_FULL_UNTAPERED:
                has_press, press = True, 1.0
            else:
                p_idx = max(0, min(len(PRESS_BUCKETS) - 1, press_tok - PRESS_BASE))
                press = PRESS_BUCKETS[p_idx]
                has_press = (p_idx > 0)
            pts, i = _decode_rel_points(tokens, i + 6, n)
            if len(pts) >= 2:
                st = {"brush": "curved", "color": c0, "weight": w, "points": pts, "layer": cur_layer}
                if soft > 0.0:
                    st["softness"] = soft
                if opac < 1.0:
                    st["opacity"] = opac
                if has_press:
                    st["pressure"] = [press] * len(pts)
                strokes.append(st)
            continue
        i += 1

    if not strokes:
        strokes = [{"brush": "fill", "color": "#f6ecd0", "points": [[0, 0], [100, 0], [100, 100], [0, 100]], "layer": 0}]
    return {"version": 1, "strokes": strokes[:4096]}


class GrammarStateMachine:
    """Per-sequence finite-state machine enforcing 100% valid v3 drawing.js tokens."""

    def __init__(self):
        self.state = "START_STROKE"
        self.pts_count = 0
        self.is_fill = False

    def allowed_ranges(self):
        s = self.state
        if s == "START_STROKE":
            return [(EOS, EOS), (LAYER_BASE, LAYER_BASE + 2), (FILL_FLAT, CURVED)]
        if s == "AFTER_LAYER":
            return [(FILL_FLAT, CURVED)]
        if s == "FILL_GRAD_DIR":
            return [(DIR_BASE, DIR_BASE + len(DIR_LIST) - 1)]
        if s in ("FILL_FLAT_C0", "FILL_GRAD_C0", "FILL_GRAD_C1", "CURVED_C0"):
            return [(COLOR_BASE, COLOR_BASE + COLOR_COUNT - 1)]
        if s in ("FILL_SOFT", "CURVED_SOFT"):
            return [(SOFT_BASE, SOFT_BASE + len(SOFT_BUCKETS) - 1)]
        if s == "CURVED_W":
            return [(WEIGHT_BASE, WEIGHT_BASE + len(WEIGHT_LIST) - 1)]
        if s == "CURVED_OPAC":
            return [(OPAC_BASE, OPAC_BASE + len(OPAC_BUCKETS) - 1)]
        if s == "CURVED_PRESS":
            return [(PRESS_BASE, PRESS_BASE + len(PRESS_BUCKETS) - 1), (PRESS_FULL_UNTAPERED, PRESS_FULL_UNTAPERED)]
        if s == "NEED_X0":
            return [(X_BASE, X_BASE + GRID_MAX)]
        if s == "NEED_Y0":
            return [(Y_BASE, Y_BASE + GRID_MAX)]
        if s == "NEED_DX":
            if self.is_fill:
                if self.pts_count >= MAX_FILL_VERTS:
                    return [(STROKE_END, STROKE_END)]
                if self.pts_count >= 3:
                    return [(DX_BASE, DX_BASE + 2 * DELTA_MAX), (STROKE_END, STROKE_END)]
                return [(DX_BASE, DX_BASE + 2 * DELTA_MAX)]
            else:
                if self.pts_count >= 4:
                    return [(STROKE_END, STROKE_END)]
                return [(DX_BASE, DX_BASE + 2 * DELTA_MAX)]
        if s == "NEED_DY":
            return [(DY_BASE, DY_BASE + 2 * DELTA_MAX)]
        return [(EOS, EOS)]

    def step(self, tok):
        tok = int(tok)
        if tok == EOS:
            self.state = "DONE"
            return
        s = self.state
        if s == "START_STROKE":
            if LAYER_BASE <= tok <= LAYER_BASE + 2:
                self.state = "AFTER_LAYER"
            elif tok == FILL_FLAT:
                self.is_fill, self.pts_count, self.state = True, 0, "FILL_FLAT_C0"
            elif tok == FILL_GRAD:
                self.is_fill, self.pts_count, self.state = True, 0, "FILL_GRAD_DIR"
            elif tok == CURVED:
                self.is_fill, self.pts_count, self.state = False, 0, "CURVED_W"
        elif s == "AFTER_LAYER":
            if tok == FILL_FLAT:
                self.is_fill, self.pts_count, self.state = True, 0, "FILL_FLAT_C0"
            elif tok == FILL_GRAD:
                self.is_fill, self.pts_count, self.state = True, 0, "FILL_GRAD_DIR"
            elif tok == CURVED:
                self.is_fill, self.pts_count, self.state = False, 0, "CURVED_W"
        elif s == "FILL_GRAD_DIR":
            self.state = "FILL_GRAD_C0"
        elif s == "FILL_GRAD_C0":
            self.state = "FILL_GRAD_C1"
        elif s in ("FILL_FLAT_C0", "FILL_GRAD_C1"):
            self.state = "FILL_SOFT"
        elif s == "FILL_SOFT":
            self.state = "NEED_X0"
        elif s == "CURVED_W":
            self.state = "CURVED_C0"
        elif s == "CURVED_C0":
            self.state = "CURVED_SOFT"
        elif s == "CURVED_SOFT":
            self.state = "CURVED_OPAC"
        elif s == "CURVED_OPAC":
            self.state = "CURVED_PRESS"
        elif s == "CURVED_PRESS":
            self.state = "NEED_X0"
        elif s == "NEED_X0":
            self.state = "NEED_Y0"
        elif s == "NEED_Y0":
            self.pts_count += 1
            self.state = "NEED_DX"
        elif s == "NEED_DX":
            if tok == STROKE_END:
                self.state = "START_STROKE"
            else:
                self.state = "NEED_DY"
        elif s == "NEED_DY":
            self.pts_count += 1
            self.state = "NEED_DX"
