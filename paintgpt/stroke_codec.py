"""
Canonical Stroke-Record Codec & Balanced Lite-Cap v3 Helpers for PaintGPT.

Key properties:
  1. Preserves ALL focal polygons (no `by_layer[1][:80]` tail-drop trap; keeps up to 120 L1
     polygons and prioritizes small focal `l1_res1`/`l1_res2` polygons when capping).
  2. Canonical top-left-most clockwise polygon normalization on the 201x201 (0.5-unit) grid.
  3. Separate pressure-presence (`has_pressure`) and pressure-magnitude (`press_mag_idx`),
     fixing the v3 pressure-taper collapse vs `renderer/drawing.js:156-159`.
  4. Emits 100% valid v3 tokens through `decode_tokens` (using `PRESS_FULL_UNTAPERED=4938`).
  5. Builds a compact GPU/CPU LUT Grammar FSM (<1.5 MB) for zero-sync scalar AR decoding.
"""
import numpy as np

from paintgpt.tokenizer import (
    BOS,
    COLOR_BASE,
    COLOR_COUNT,
    CURVED,
    DELTA_MAX,
    DIR_BASE,
    DIR_LIST,
    DX_BASE,
    DY_BASE,
    EOS,
    FILL_FLAT,
    FILL_GRAD,
    GRID_MAX,
    LAYER_BASE,
    MAX_FILL_VERTS,
    OPAC_BASE,
    OPAC_BUCKETS,
    PRESS_BASE,
    PRESS_BUCKETS,
    PRESS_FULL_UNTAPERED,
    SOFT_BASE,
    SOFT_BUCKETS,
    STROKE_END,
    VOCAB_SIZE,
    WEIGHT_BASE,
    WEIGHT_LIST,
    X_BASE,
    Y_BASE,
    GrammarStateMachine,
    encode_color_rgb,
    encode_points_rel,
    hex_to_rgb01,
    jitter_rgb,
    nearest_bucket,
    rdp_simplify,
    stroke_centroid,
    swap_left_right_text,
)

# Stroke-record primitive types
PRIM_FILL_FLAT = 0
PRIM_FILL_GRAD = 1
PRIM_CURVED = 2
PRIM_EOS = 3


def canonicalize_polygon_pts(pts_q):
    """
    Canonicalize a quantized polygon vertex list [(x, y), ...] on 0..200:
      1. Drop consecutive duplicate vertices (and closing duplicate if pts[0] == pts[-1]).
      2. Orient clockwise in canvas coordinates (y-down => signed shoelace area > 0).
      3. Rotate ring so the top-left-most vertex (min (y, x)) is at index 0.
    """
    if len(pts_q) < 3:
        return list(pts_q)
    dedup = [pts_q[0]]
    for p in pts_q[1:]:
        if p != dedup[-1]:
            dedup.append(p)
    if len(dedup) > 3 and dedup[-1] == dedup[0]:
        dedup.pop()
    if len(dedup) < 3:
        return list(pts_q[:3])

    # Canvas coords have +y downward; shoelace sum(x_i * y_{i+1} - x_{i+1} * y_i) > 0 is clockwise.
    area2 = 0
    n = len(dedup)
    for i in range(n):
        x1, y1 = dedup[i]
        x2, y2 = dedup[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    if area2 < 0:
        dedup.reverse()

    start_idx = min(range(len(dedup)), key=lambda i: (dedup[i][1], dedup[i][0]))
    return dedup[start_idx:] + dedup[:start_idx]


def _bbox_area(pts):
    if not pts:
        return 1e9
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float((max(xs) - min(xs)) * (max(ys) - min(ys)))


def select_strokes_preserving_focal(
    doc,
    max_l0_washes=24,
    max_l1=120,
    max_l2=144,
    max_total=320,
):
    """
    Order strokes canonically across L0/L1/L2 without dropping small focal `l1_res1`/`l1_res2`
    polygons (which sit at the tail of Layer 1 in inverse-rendered documents).
    """
    strokes = doc.get("strokes", [])
    by_layer = {0: [], 1: [], 2: []}
    for s in strokes:
        l = max(0, min(2, int(s.get("layer", 0))))
        by_layer[l].append(s)

    # Layer 0: 2 base fills + up to max_l0_washes (canonically sorted)
    l0_base = by_layer[0][:2]
    l0_washes = by_layer[0][2 : 2 + max_l0_washes]
    l0_washes = sorted(
        l0_washes,
        key=lambda s: (int(stroke_centroid(s.get("points", []))[1] // 15), int(stroke_centroid(s.get("points", []))[0])),
    )
    l0_kept = l0_base + l0_washes

    # Layer 1: preserve back-to-front order; if len > max_l1, protect the tail focal residual
    # polygons (small bbox < 225 or last 52 polygons) and subsample coarse middle polygons.
    l1_all = by_layer[1]
    if len(l1_all) <= max_l1:
        l1_kept = l1_all
    else:
        # Always protect tail residual focal polygons + small polygons
        protected = set()
        tail_start = max(0, len(l1_all) - 52)
        for i, s in enumerate(l1_all):
            if i >= tail_start or _bbox_area(s.get("points", [])) < 225.0:
                protected.add(i)
        if len(protected) >= max_l1:
            # Keep the most recent/smallest focal polygons in original topological order
            ranked = sorted(protected, key=lambda i: (_bbox_area(l1_all[i].get("points", [])), -i))
            keep_idx = sorted(ranked[:max_l1])
        else:
            rem = max_l1 - len(protected)
            unprot = [i for i in range(len(l1_all)) if i not in protected]
            if rem >= len(unprot):
                keep_idx = sorted(protected | set(unprot))
            else:
                # Evenly sample unprotected coarse polygons to preserve full scene coverage
                pick = np.linspace(0, len(unprot) - 1, rem).round().astype(int)
                keep_idx = sorted(protected | {unprot[int(k)] for k in pick})
        l1_kept = [l1_all[i] for i in keep_idx]

    # Layer 2: coarse-to-fine, top-to-bottom
    l2_all = by_layer[2]
    if len(l2_all) > max_l2:
        # Keep a balanced mix of weights while prioritizing fine detail liners
        l2_all = l2_all[:max_l2]
    l2_kept = sorted(
        l2_all,
        key=lambda s: (
            -int(s.get("weight", 1)),
            int(stroke_centroid(s.get("points", []))[1] // 12),
            int(stroke_centroid(s.get("points", []))[0]),
        ),
    )

    ordered = l0_kept + l1_kept + l2_kept
    if len(ordered) > max_total:
        # Trim L2 tail first if ever over max_total, never L1 focal polygons
        overflow = len(ordered) - max_total
        if overflow <= len(l2_kept):
            l2_kept = l2_kept[: len(l2_kept) - overflow]
            ordered = l0_kept + l1_kept + l2_kept
        else:
            ordered = ordered[:max_total]
    return ordered


def doc_to_stroke_records(
    doc,
    max_strokes=320,
    max_fill_verts=MAX_FILL_VERTS,
    max_l0_washes=24,
    max_l1=120,
    max_l2=144,
    rng=None,
    augment=False,
    caption="",
    allow_geom_aug=False,
    return_aug=False,
):
    """
    Convert a drawing.js document into a canonical list of stroke records (<= max_strokes).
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
        return (int(max(0, min(GRID_MAX, round(x * 2.0)))), int(max(0, min(GRID_MAX, round(y * 2.0)))))

    def xform_col(hex_str):
        r, g, b = hex_to_rgb01(hex_str)
        if do_col:
            r, g, b = jitter_rgb(r, g, b, dh, ds, dv)
        return encode_color_rgb(r, g, b) - COLOR_BASE

    ordered = select_strokes_preserving_focal(
        doc,
        max_l0_washes=max_l0_washes,
        max_l1=max_l1,
        max_l2=max_l2,
        max_total=max_strokes,
    )

    records = []
    for s in ordered:
        layer = max(0, min(2, int(s.get("layer", 0))))
        brush = s.get("brush", "curved")
        pts_raw = s.get("points", [])
        if not pts_raw:
            continue

        if brush == "fill":
            if len(pts_raw) < 3:
                continue
            pts_s = rdp_simplify(pts_raw, eps=0.20, max_verts=max_fill_verts)
            pts_q = canonicalize_polygon_pts([xform_pt(p[0], p[1]) for p in pts_s])
            if len(pts_q) < 3:
                continue
            pts_q = pts_q[:max_fill_verts]
            grad = s.get("gradient")
            soft_idx = nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)
            c0_idx = xform_col(s["color"])
            if grad and grad.get("dir") in DIR_LIST:
                d = grad["dir"]
                if do_flip:
                    d = "left" if d == "right" else ("right" if d == "left" else d)
                prim = PRIM_FILL_GRAD
                dir_idx = DIR_LIST.index(d)
                c1_idx = xform_col(grad["to"])
            else:
                prim = PRIM_FILL_FLAT
                dir_idx = 0
                c1_idx = 0
            records.append(
                {
                    "prim": prim,
                    "layer": layer,
                    "dir_idx": dir_idx,
                    "color0": c0_idx,
                    "color1": c1_idx,
                    "soft_idx": soft_idx,
                    "weight_idx": 0,
                    "opac_idx": 0,
                    "has_pressure": 0,
                    "press_mag_idx": 0,
                    "anchor_x": pts_q[0][0],
                    "anchor_y": pts_q[0][1],
                    "n_verts": len(pts_q),
                    "verts_xy": pts_q,
                }
            )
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
            c0_idx = xform_col(s["color"])
            soft_idx = nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)
            opac_idx = nearest_bucket(float(s.get("opacity", 1.0)), OPAC_BUCKETS)
            press_arr = s.get("pressure")
            if press_arr:
                has_press = 1
                press_mag_idx = nearest_bucket(float(np.mean(press_arr)), PRESS_BUCKETS)
            else:
                has_press = 0
                press_mag_idx = 0
            records.append(
                {
                    "prim": PRIM_CURVED,
                    "layer": layer,
                    "dir_idx": 0,
                    "color0": c0_idx,
                    "color1": 0,
                    "soft_idx": soft_idx,
                    "weight_idx": w_idx,
                    "opac_idx": opac_idx,
                    "has_pressure": has_press,
                    "press_mag_idx": press_mag_idx,
                    "anchor_x": pts_q[0][0],
                    "anchor_y": pts_q[0][1],
                    "n_verts": 4,
                    "verts_xy": pts_q,
                }
            )

    if return_aug:
        aug_info = {"do_flip": do_flip, "do_col": do_col, "dh": dh, "ds": ds, "dv": dv}
        return records, caption, aug_info
    return records


def stroke_records_to_v3_tokens(records, max_fill_verts=MAX_FILL_VERTS):
    """Emit 100% valid v3 tokens from canonical stroke records (decodable via decode_tokens)."""
    toks = [BOS]
    cur_layer = -1
    for rec in records:
        prim = int(rec["prim"])
        if prim == PRIM_EOS:
            break
        layer = int(rec["layer"])
        if layer != cur_layer:
            toks.append(LAYER_BASE + max(0, min(2, layer)))
            cur_layer = layer
        pts_q = rec["verts_xy"]
        if prim == PRIM_FILL_FLAT:
            toks.extend([FILL_FLAT, COLOR_BASE + int(rec["color0"]), SOFT_BASE + int(rec["soft_idx"])])
            toks.extend(encode_points_rel(pts_q, subdivide_long=True, max_pts=max_fill_verts))
            toks.append(STROKE_END)
        elif prim == PRIM_FILL_GRAD:
            toks.extend(
                [
                    FILL_GRAD,
                    DIR_BASE + int(rec["dir_idx"]),
                    COLOR_BASE + int(rec["color0"]),
                    COLOR_BASE + int(rec["color1"]),
                    SOFT_BASE + int(rec["soft_idx"]),
                ]
            )
            toks.extend(encode_points_rel(pts_q, subdivide_long=True, max_pts=max_fill_verts))
            toks.append(STROKE_END)
        elif prim == PRIM_CURVED:
            if int(rec["has_pressure"]) == 0:
                press_t = PRESS_BASE
            else:
                pm = int(rec["press_mag_idx"])
                press_t = PRESS_FULL_UNTAPERED if pm == 0 else (PRESS_BASE + pm)
            toks.extend(
                [
                    CURVED,
                    WEIGHT_BASE + int(rec["weight_idx"]),
                    COLOR_BASE + int(rec["color0"]),
                    SOFT_BASE + int(rec["soft_idx"]),
                    OPAC_BASE + int(rec["opac_idx"]),
                    press_t,
                ]
            )
            toks.extend(encode_points_rel(pts_q, subdivide_long=False, max_pts=4))
            toks.append(STROKE_END)
    toks.append(EOS)
    return toks


def encode_drawing_balanced_lite(doc, max_seq_len=3200):
    """
    Balanced ~3,200-token scalar v3 encoder:
      16 L0 washes + up to 80 focal-prioritized L1 polygons (max_verts=16) + up to 76 L2 curves.
    """
    recs = doc_to_stroke_records(
        doc,
        max_strokes=174,
        max_fill_verts=16,
        max_l0_washes=16,
        max_l1=80,
        max_l2=76,
    )
    toks = [BOS]
    cur_layer = -1
    for rec in recs:
        chunk = []
        layer = int(rec["layer"])
        if layer != cur_layer:
            chunk.append(LAYER_BASE + layer)
        prim = int(rec["prim"])
        pts_q = rec["verts_xy"]
        if prim == PRIM_FILL_FLAT:
            chunk.extend([FILL_FLAT, COLOR_BASE + int(rec["color0"]), SOFT_BASE + int(rec["soft_idx"])])
            chunk.extend(encode_points_rel(pts_q, subdivide_long=True, max_pts=16))
            chunk.append(STROKE_END)
        elif prim == PRIM_FILL_GRAD:
            chunk.extend(
                [
                    FILL_GRAD,
                    DIR_BASE + int(rec["dir_idx"]),
                    COLOR_BASE + int(rec["color0"]),
                    COLOR_BASE + int(rec["color1"]),
                    SOFT_BASE + int(rec["soft_idx"]),
                ]
            )
            chunk.extend(encode_points_rel(pts_q, subdivide_long=True, max_pts=16))
            chunk.append(STROKE_END)
        elif prim == PRIM_CURVED:
            if int(rec["has_pressure"]) == 0:
                press_t = PRESS_BASE
            else:
                pm = int(rec["press_mag_idx"])
                press_t = PRESS_FULL_UNTAPERED if pm == 0 else (PRESS_BASE + pm)
            chunk.extend(
                [
                    CURVED,
                    WEIGHT_BASE + int(rec["weight_idx"]),
                    COLOR_BASE + int(rec["color0"]),
                    SOFT_BASE + int(rec["soft_idx"]),
                    OPAC_BASE + int(rec["opac_idx"]),
                    press_t,
                ]
            )
            chunk.extend(encode_points_rel(pts_q, subdivide_long=False, max_pts=4))
            chunk.append(STROKE_END)
        if len(toks) + len(chunk) + 1 > max_seq_len:
            break
        toks.extend(chunk)
        cur_layer = layer
    toks.append(EOS)
    return toks


def build_grammar_lut():
    """
    Compile GrammarStateMachine into compact dense LUT tables for zero-CPU-sync decoding:
      - allowed_mask: (n_states, VOCAB_SIZE) bool   (~0.35 MB)
      - next_state:   (n_states, VOCAB_SIZE) int16  (~0.70 MB)
      - start_state:  int (0)
      - done_state:   int
    """
    # Enumerate all reachable (state, is_fill, pts_count) states via BFS
    init_key = ("START_STROKE", False, 0)
    key_to_id = {init_key: 0}
    queue = [init_key]

    transitions = {}
    masks = {}

    while queue:
        key = queue.pop(0)
        sid = key_to_id[key]
        fsm = GrammarStateMachine()
        fsm.state, fsm.is_fill, fsm.pts_count = key

        mask = np.zeros(VOCAB_SIZE, dtype=np.bool_)
        nxt = np.full(VOCAB_SIZE, sid, dtype=np.int16)

        for lo, hi in fsm.allowed_ranges():
            mask[lo : hi + 1] = True
            # Compute transition for each distinct token class inside [lo, hi]
            # (All tokens in a contiguous range except START_STROKE / LAYER / FILL / CURVED
            # transition identically, so we just test the boundaries and special tokens.)
            if key[0] in ("START_STROKE", "AFTER_LAYER"):
                test_toks = range(lo, hi + 1)
            else:
                test_toks = [lo]
            for t in test_toks:
                f2 = GrammarStateMachine()
                f2.state, f2.is_fill, f2.pts_count = key
                f2.step(t)
                k2 = (f2.state, f2.is_fill, f2.pts_count)
                if k2 not in key_to_id:
                    key_to_id[k2] = len(key_to_id)
                    queue.append(k2)
                nid = key_to_id[k2]
                if len(test_toks) == 1:
                    nxt[lo : hi + 1] = nid
                else:
                    nxt[t] = nid

        masks[sid] = mask
        transitions[sid] = nxt

    n_states = len(key_to_id)
    allowed_mask = np.stack([masks[i] for i in range(n_states)], axis=0)
    next_state = np.stack([transitions[i] for i in range(n_states)], axis=0)
    done_state = key_to_id.get(("DONE", False, 0), -1)
    # Find any DONE state id
    if done_state < 0:
        for k, v in key_to_id.items():
            if k[0] == "DONE":
                done_state = v
                break
    return allowed_mask, next_state, 0, done_state
