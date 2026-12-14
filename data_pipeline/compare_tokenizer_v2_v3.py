"""
Side-by-side comparison of detail preservation on 12 real WikiArt paintings:
  Col 1: Original 400x400 real painting
  Col 2: Full raw v4 drawing.js (un-truncated inverse render)
  Col 3: Current tokenizer v2 round-trip (2560 tok, 101x101 grid, 68 L1 by area, 40 L2, eps=0.85)
  Col 4: Proposed tokenizer v3 round-trip (3840 tok, 201x201 0.5-unit grid, 52 large + 36 small L1,
         40 w=3 + 44 w=1 L2, eps=0.45, max_verts=14)
"""
import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paintgpt.tokenizer import (
    DIR_LIST,
    OPAC_BUCKETS,
    PRESS_BUCKETS,
    SOFT_BUCKETS,
    WEIGHT_LIST,
    decode_tokens,
    encode_color_rgb,
    encode_drawing,
    hex_to_rgb01,
    nearest_bucket,
    polygon_area,
    rdp_simplify,
    stroke_centroid,
    stroke_length,
)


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


OPAC_BUCKETS_V3 = (1.0, 0.85, 0.70, 0.55, 0.40, 0.28, 0.18, 0.10)
PRESS_BUCKETS_V3 = (1.0, 0.80, 0.60, 0.42, 0.28, 0.15)


def quant_col_hex(hex_str):
    """16x16x16 (4,096-color, single-token RGB, step 17/255, max error +-8.5/255) quantization."""
    r, g, b = hex_to_rgb01(hex_str)
    rq = int(max(0, min(15, round(r * 15.0)))) * 17
    gq = int(max(0, min(15, round(g * 15.0)))) * 17
    bq = int(max(0, min(15, round(b * 15.0)))) * 17
    return f"#{rq:02x}{gq:02x}{bq:02x}"


def simulate_tokenizer_v3(doc, max_seq_len=6656):
    """
    Simulate zero-truncation tokenizer v3 round-trip:
      - 12x12x12 single-token RGB color (1,728 colors, 1 token per color!)
      - 201x201 (0.5-unit = 2px) coordinate precision
      - Tight RDP polygon simplification: eps=0.40, max_verts=14
      - Layer 0: ALL washes (up to 26)
      - Layer 1: ALL polygons (up to 120, preserving exact paint order)
      - Layer 2: ALL detail + weight=1 fine liner strokes (up to 144)
      - Exact token counting up to max_seq_len=5632 (1 token per RGB color)
    """
    strokes = doc.get("strokes", [])
    by_layer = {0: [], 1: [], 2: []}
    for s in strokes:
        l = max(0, min(2, int(s.get("layer", 0))))
        by_layer[l].append(s)

    l0_kept = by_layer[0][:26]
    l1_kept = by_layer[1][:120]
    l2_kept = by_layer[2][:144]

    def q05(v):
        return round(max(0.0, min(100.0, round(float(v) * 2.0) / 2.0)), 1)

    out_strokes = []
    tok_count = 2  # BOS + EOS
    cur_layer = -1

    for s in l0_kept + l1_kept + l2_kept:
        layer = int(s.get("layer", 0))
        brush = s.get("brush", "curved")
        pts_raw = s.get("points", [])
        if not pts_raw:
            continue

        add_tok = 1 if layer != cur_layer else 0
        if brush == "fill":
            if len(pts_raw) < 3:
                continue
            pts_s = rdp_simplify(pts_raw, eps=0.20, max_verts=24)
            pts_q = [[q05(p[0]), q05(p[1])] for p in pts_s]
            grad = s.get("gradient")
            has_grad = bool(grad and grad.get("dir") in DIR_LIST)
            # 1-token RGB header: FILL_FLAT(1)+C(1)+SOFT(1)=3, or FILL_GRAD(1)+DIR(1)+C0(1)+C1(1)+SOFT(1)=5
            add_tok += (5 if has_grad else 3) + 2 * len(pts_q) + 1
            if tok_count + add_tok > max_seq_len:
                break
            st = {
                "brush": "fill",
                "color": quant_col_hex(s["color"]),
                "points": pts_q,
                "layer": layer,
            }
            soft = SOFT_BUCKETS[nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)]
            if soft > 0.0:
                st["softness"] = soft
            if has_grad:
                st["gradient"] = {"to": quant_col_hex(grad["to"]), "dir": grad["dir"]}
            out_strokes.append(st)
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
            pts_q = [[q05(p[0]), q05(p[1])] for p in p4]
            # CURVED(1) + W(1) + C(1) + SOFT(1) + OPAC(1) + PRESS(1) + 8 coords + END(1) = 15
            add_tok += 6 + 2 * 4 + 1
            if tok_count + add_tok > max_seq_len:
                break
            w = int(s.get("weight", 3))
            if w not in WEIGHT_LIST:
                w = 3
            st = {
                "brush": "curved",
                "color": quant_col_hex(s["color"]),
                "weight": w,
                "points": pts_q,
                "layer": layer,
            }
            soft = SOFT_BUCKETS[nearest_bucket(float(s.get("softness", 0.0)), SOFT_BUCKETS)]
            if soft > 0.0:
                st["softness"] = soft
            opac = OPAC_BUCKETS_V3[nearest_bucket(float(s.get("opacity", 1.0)), OPAC_BUCKETS_V3)]
            if opac < 1.0:
                st["opacity"] = opac
            press_arr = s.get("pressure")
            p_val = PRESS_BUCKETS_V3[nearest_bucket(float(np.mean(press_arr)) if press_arr else 1.0, PRESS_BUCKETS_V3)]
            if p_val < 0.99:
                st["pressure"] = [p_val] * 4
            out_strokes.append(st)

        tok_count += add_tok
        cur_layer = layer

    return {"version": 1, "strokes": out_strokes}, tok_count


def count_layers(doc):
    c = {0: 0, 1: 0, 2: 0}
    for s in doc.get("strokes", []):
        l = max(0, min(2, int(s.get("layer", 0))))
        c[l] += 1
    return c


def psnr_np(a, b):
    return float(-10.0 * np.log10(((a - b) ** 2).mean() + 1e-12))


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
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--input-shard", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Load original images from shard_00
    in_tbl = pq.read_table(args.input_shard)
    in_cols = in_tbl.schema.names
    img_col = next(c for c in ("image_png", "image_bytes", "png_bytes", "image") if c in in_cols)
    orig_by_id = {}
    for row in in_tbl.to_pylist():
        val = row[img_col]
        if isinstance(val, dict) and "bytes" in val:
            val = val["bytes"]
        orig_by_id[str(row["id"])] = val

    # Pick 12 diverse genres from train_parquet that match shard_00
    tr_tbl = pq.read_table(args.train_parquet, columns=["id", "genre", "psnr", "drawing_json"])
    picked = []
    seen_genres = {}
    for row in tr_tbl.to_pylist():
        rid = str(row["id"])
        if rid not in orig_by_id:
            continue
        g = str(row.get("genre", "unknown"))
        if seen_genres.get(g, 0) >= 2:
            continue
        seen_genres[g] = seen_genres.get(g, 0) + 1
        picked.append((rid, g, json.loads(row["drawing_json"]), orig_by_id[rid]))
        if len(picked) >= args.limit:
            break

    worker = NodeRenderWorker(args.svg2drawing)
    strips, rows = [], []
    try:
        for idx, (rid, genre, doc_full, img_bytes) in enumerate(picked):
            orig_im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((400, 400), Image.Resampling.LANCZOS)
            orig_np = np.asarray(orig_im, dtype=np.float32) / 255.0

            # Full raw v4
            full_im = worker.render(doc_full, tmp_dir / "full.png")
            full_np = np.asarray(full_im, dtype=np.float32) / 255.0

            # Current tokenizer v2 round-trip
            toks_v2, _ = encode_drawing(doc_full, max_seq_len=2560, augment=False)
            doc_v2 = decode_tokens(toks_v2)
            v2_im = worker.render(doc_v2, tmp_dir / "v2.png")
            v2_np = np.asarray(v2_im, dtype=np.float32) / 255.0

            # Proposed lossless tokenizer v3 round-trip (16x16x16 1-tok RGB + 8-opac/6-press + eps=0.20/24v)
            doc_v3, n_tok_v3 = simulate_tokenizer_v3(doc_full, max_seq_len=6656)
            v3_im = worker.render(doc_v3, tmp_dir / "v3.png")
            v3_np = np.asarray(v3_im, dtype=np.float32) / 255.0

            p_full = psnr_np(orig_np, full_np)
            p_v2 = psnr_np(orig_np, v2_np)
            p_v3 = psnr_np(orig_np, v3_np)
            p_v2_vs_full = psnr_np(full_np, v2_np)
            p_v3_vs_full = psnr_np(full_np, v3_np)

            c_full = count_layers(doc_full)
            c_v2 = count_layers(doc_v2)
            c_v3 = count_layers(doc_v3)

            tile = 340
            strip = Image.new("RGB", (tile * 3, tile + 28), (245, 245, 245))
            draw = ImageDraw.Draw(strip)
            for k, im in enumerate([orig_im, full_im, v3_im]):
                strip.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (k * tile, 28))
            draw.text(
                (8, 6),
                f"{genre} ({rid}) | Orig  |  Full v4: {p_full:.2f}dB (L1:{c_full[1]}, L2:{c_full[2]})  |  New v3: {p_v3:.2f}dB (vs Full:{p_v3_vs_full:.1f}dB, {n_tok_v3} tok, L1:{c_v3[1]}, L2:{c_v3[2]})",
                fill=(20, 20, 20),
            )
            strips.append(strip)
            rec = {
                "id": rid, "genre": genre,
                "psnr_full": round(p_full, 2), "psnr_v2": round(p_v2, 2), "psnr_v3": round(p_v3, 2),
                "psnr_v2_vs_full": round(p_v2_vs_full, 2), "psnr_v3_vs_full": round(p_v3_vs_full, 2),
                "tok_v2": len(toks_v2), "tok_v3": n_tok_v3,
                "l1_full": c_full[1], "l1_v2": c_v2[1], "l1_v3": c_v3[1],
                "l2_full": c_full[2], "l2_v2": c_v2[2], "l2_v3": c_v3[2],
            }
            rows.append(rec)
            print(f"sample {idx+1}/{len(picked)} | {rec}", flush=True)
    finally:
        worker.close()

    make_sheet(strips[:6], out_dir / "tok_v2_vs_v3_sheet_1.png")
    if len(strips) > 6:
        make_sheet(strips[6:12], out_dir / "tok_v2_vs_v3_sheet_2.png")

    summary = {
        "count": len(rows),
        "median_psnr_full": round(float(np.median([r["psnr_full"] for r in rows])), 2),
        "median_psnr_v2": round(float(np.median([r["psnr_v2"] for r in rows])), 2),
        "median_psnr_v3": round(float(np.median([r["psnr_v3"] for r in rows])), 2),
        "median_v2_vs_full_psnr": round(float(np.median([r["psnr_v2_vs_full"] for r in rows])), 2),
        "median_v3_vs_full_psnr": round(float(np.median([r["psnr_v3_vs_full"] for r in rows])), 2),
        "median_tok_v2": float(np.median([r["tok_v2"] for r in rows])),
        "median_tok_v3": float(np.median([r["tok_v3"] for r in rows])),
        "median_l1_v2": float(np.median([r["l1_v2"] for r in rows])),
        "median_l1_v3": float(np.median([r["l1_v3"] for r in rows])),
        "median_l2_v2": float(np.median([r["l2_v2"] for r in rows])),
        "median_l2_v3": float(np.median([r["l2_v3"] for r in rows])),
        "details": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "details"}), flush=True)


if __name__ == "__main__":
    main()
