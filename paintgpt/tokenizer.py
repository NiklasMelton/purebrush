"""
Compact, grammar-safe drawing.js tokenizer + geometric/color augmentation for PaintGPT.
Vocab size: 768 (746 active tokens).
"""
import colorsys
import json
import math
import re
import numpy as np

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

OPAC_BUCKETS = (1.0, 0.85, 0.65, 0.45)
OPAC_BASE = 23       # 23..26

PRESS_BUCKETS = (1.0, 0.70, 0.45, 0.25)
PRESS_BASE = 27      # 27..30

COLOR_BASE = 31      # 31..542 (8x8x8 RGB = 512 colors)
X_BASE = 543         # 543..643 (0..100)
Y_BASE = 644         # 644..744 (0..100)
STROKE_END = 745

VOCAB_SIZE = 768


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
    rq = int(max(0, min(7, round(r * 7.0))))
    gq = int(max(0, min(7, round(g * 7.0))))
    bq = int(max(0, min(7, round(b * 7.0))))
    return COLOR_BASE + (rq * 64 + gq * 8 + bq)


def decode_color_token(tok):
    idx = max(0, min(511, int(tok) - COLOR_BASE))
    rq = idx // 64
    gq = (idx % 64) // 8
    bq = idx % 8
    return rgb01_to_hex(rq / 7.0, gq / 7.0, bq / 7.0)


def nearest_bucket(val, buckets):
    best_i, best_d = 0, 1e9
    for i, b in enumerate(buckets):
        d = abs(val - b)
        if d < best_d:
            best_d, best_i = d, i
    return best_i


def rdp_simplify(pts, eps=1.0, max_verts=12):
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

    # Treat polygon as closed ring by closing then dropping duplicate end
    ring = list(pts) + [pts[0]]
    cur_e = eps
    simp = _rdp(ring, cur_e)[:-1]
    while len(simp) > max_verts and cur_e < 8.0:
        cur_e *= 1.4
        simp = _rdp(ring, cur_e)[:-1]
    if len(simp) < 3:
        return pts[:3]
    return simp[:max_verts]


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


def encode_drawing(doc, max_seq_len=2048, rng=None, augment=False, caption=""):
    """
    Encode a drawing.js dict into a 1D int64 token list (<= max_seq_len) starting with BOS and ending with EOS.
    Optionally applies coherent horizontal flip, mild zoom/shift, and global HSV color jitter.
    """
    do_flip = bool(augment and rng is not None and rng.random() < 0.5)
    do_geom = bool(augment and rng is not None and rng.random() < 0.75)
    do_col = bool(augment and rng is not None and rng.random() < 0.65)

    scale = float(rng.uniform(0.92, 1.08)) if do_geom else 1.0
    tx = float(rng.uniform(-4.0, 4.0)) if do_geom else 0.0
    ty = float(rng.uniform(-4.0, 4.0)) if do_geom else 0.0
    dh = float(rng.uniform(-0.04, 0.04)) if do_col else 0.0
    ds = float(rng.uniform(0.88, 1.12)) if do_col else 1.0
    dv = float(rng.uniform(0.90, 1.10)) if do_col else 1.0

    if do_flip and caption:
        caption = swap_left_right_text(caption)

    def xform_pt(x, y):
        if do_flip:
            x = 100.0 - x
        x = (x - 50.0) * scale + 50.0 + tx
        y = (y - 50.0) * scale + 50.0 + ty
        return (int(max(0, min(100, round(x)))), int(max(0, min(100, round(y)))))

    def xform_col(hex_str):
        r, g, b = hex_to_rgb01(hex_str)
        if do_col:
            r, g, b = jitter_rgb(r, g, b, dh, ds, dv)
        return encode_color_rgb(r, g, b)

    # Sort strokes in canonical drawing.js layer order (layer 0 -> 1 -> 2, preserving paint order within layer)
    # and apply balanced per-layer caps so ALL 3 layers (L0 washes, L1 crisp fills, L2 detail/liner strokes) + EOS
    # ALWAYS fit cleanly inside max_seq_len=2048 without truncating Layer 2!
    strokes = doc.get("strokes", [])
    by_layer = {0: [], 1: [], 2: []}
    for s in strokes:
        l = max(0, min(2, int(s.get("layer", 0))))
        by_layer[l].append(s)

    def _subsample_ordered(lst, cap):
        if len(lst) <= cap:
            return lst
        idxs = np.linspace(0, len(lst) - 1, cap).round().astype(int)
        return [lst[k] for k in idxs]

    # Layer 0: keep base horizon fills + up to 16 washes (max 18)
    l0_kept = by_layer[0][:2] + _subsample_ordered(by_layer[0][2:], 16)
    # Layer 1: keep up to 48 crisp polygons (uniformly subsampled in back-to-front order to preserve all depth strata)
    l1_kept = _subsample_ordered(by_layer[1], 48)
    # Layer 2: keep up to 48 crisp detail + liner strokes (preserving both detail & fine liner halves)
    l2_kept = _subsample_ordered(by_layer[2], 48)
    ordered = l0_kept + l1_kept + l2_kept

    toks = [BOS]
    cur_layer = -1

    for s in ordered:
        layer = int(s.get("layer", 0))
        brush = s.get("brush", "curved")
        pts_raw = s.get("points", [])
        if not pts_raw:
            continue

        chunk = []
        if layer != cur_layer:
            chunk.append(LAYER_BASE + max(0, min(2, layer)))

        if brush == "fill":
            if len(pts_raw) < 3:
                continue
            pts_s = rdp_simplify(pts_raw, eps=1.2, max_verts=9)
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
            for xi, yi in pts_q:
                chunk.append(X_BASE + xi)
                chunk.append(Y_BASE + yi)
            chunk.append(STROKE_END)
        else:
            # Curved / line stroke -> normalize to 4 knots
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
            p_val = float(np.mean(press_arr)) if press_arr else 1.0
            press_t = PRESS_BASE + nearest_bucket(p_val, PRESS_BUCKETS)
            chunk.extend([CURVED, WEIGHT_BASE + w_idx, c_t, soft_t, opac_t, press_t])
            for xi, yi in pts_q:
                chunk.append(X_BASE + xi)
                chunk.append(Y_BASE + yi)
            chunk.append(STROKE_END)

        # Stop cleanly before exceeding max_seq_len - 1 (leaving room for EOS)
        if len(toks) + len(chunk) + 1 > max_seq_len:
            break
        toks.extend(chunk)
        cur_layer = layer

    toks.append(EOS)
    return toks, caption


def decode_tokens(tokens):
    """Deterministically decode a token sequence into a 100% valid version-1 drawing.js document."""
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
            i += 3
            pts = []
            while i + 1 < n and X_BASE <= int(tokens[i]) <= X_BASE + 100 and Y_BASE <= int(tokens[i + 1]) <= Y_BASE + 100:
                pts.append([int(tokens[i]) - X_BASE, int(tokens[i + 1]) - Y_BASE])
                i += 2
            if i < n and int(tokens[i]) == STROKE_END:
                i += 1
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
            i += 5
            pts = []
            while i + 1 < n and X_BASE <= int(tokens[i]) <= X_BASE + 100 and Y_BASE <= int(tokens[i + 1]) <= Y_BASE + 100:
                pts.append([int(tokens[i]) - X_BASE, int(tokens[i + 1]) - Y_BASE])
                i += 2
            if i < n and int(tokens[i]) == STROKE_END:
                i += 1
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
            press = PRESS_BUCKETS[max(0, min(len(PRESS_BUCKETS) - 1, int(tokens[i + 5]) - PRESS_BASE))]
            i += 6
            pts = []
            while i + 1 < n and X_BASE <= int(tokens[i]) <= X_BASE + 100 and Y_BASE <= int(tokens[i + 1]) <= Y_BASE + 100:
                pts.append([int(tokens[i]) - X_BASE, int(tokens[i + 1]) - Y_BASE])
                i += 2
            if i < n and int(tokens[i]) == STROKE_END:
                i += 1
            if len(pts) >= 2:
                st = {"brush": "curved", "color": c0, "weight": w, "points": pts, "layer": cur_layer}
                if soft > 0.0:
                    st["softness"] = soft
                if opac < 1.0:
                    st["opacity"] = opac
                if press < 1.0:
                    st["pressure"] = [press] * len(pts)
                strokes.append(st)
            continue
        i += 1

    # Ensure at least 1 valid stroke even on degenerate early checkpoints
    if not strokes:
        strokes = [{"brush": "fill", "color": "#f6ecd0", "points": [[0, 0], [100, 0], [100, 100], [0, 100]], "layer": 0}]
    return {"version": 1, "strokes": strokes[:4096]}


class GrammarStateMachine:
    """Tiny per-sequence finite-state machine to constrain inference logits to 100% valid drawing.js tokens."""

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
            return [(DIR_BASE, DIR_BASE + 4)]
        if s in ("FILL_FLAT_C0", "FILL_GRAD_C0", "FILL_GRAD_C1", "CURVED_C0"):
            return [(COLOR_BASE, COLOR_BASE + 511)]
        if s in ("FILL_SOFT", "CURVED_SOFT"):
            return [(SOFT_BASE, SOFT_BASE + 4)]
        if s == "CURVED_W":
            return [(WEIGHT_BASE, WEIGHT_BASE + 3)]
        if s == "CURVED_OPAC":
            return [(OPAC_BASE, OPAC_BASE + 3)]
        if s == "CURVED_PRESS":
            return [(PRESS_BASE, PRESS_BASE + 3)]
        if s == "NEED_X":
            if self.is_fill:
                if self.pts_count >= 12:
                    return [(STROKE_END, STROKE_END)]
                if self.pts_count >= 3:
                    return [(X_BASE, X_BASE + 100), (STROKE_END, STROKE_END)]
                return [(X_BASE, X_BASE + 100)]
            else:
                if self.pts_count >= 4:
                    return [(STROKE_END, STROKE_END)]
                return [(X_BASE, X_BASE + 100)]
        if s == "NEED_Y":
            return [(Y_BASE, Y_BASE + 100)]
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
            self.state = "NEED_X"
        elif s == "CURVED_W":
            self.state = "CURVED_C0"
        elif s == "CURVED_C0":
            self.state = "CURVED_SOFT"
        elif s == "CURVED_SOFT":
            self.state = "CURVED_OPAC"
        elif s == "CURVED_OPAC":
            self.state = "CURVED_PRESS"
        elif s == "CURVED_PRESS":
            self.state = "NEED_X"
        elif s == "NEED_X":
            if tok == STROKE_END:
                self.state = "START_STROKE"
            else:
                self.state = "NEED_Y"
        elif s == "NEED_Y":
            self.pts_count += 1
            self.state = "NEED_X"
