"""
Exp 1 — Matched-Reference Deterministic Vectorizer Frontier & Native Render Gate.

Evaluates paintgpt/plan_vectorizer.py against native renderer/drawing.js (via node + sharp) on:
  A. N_val held-out validation originals (default 200, from dhash_split_v1.parquet):
     - Existing dataset inverse-rendered drawing (orig_drawing) vs. original artwork
     - Deterministic plan_vectorizer at 128, 256, 512, 1024 strokes vs. original artwork
  B. Generated Stage-1 plans (from Exp 0 plans_dir, default 40 plans):
     - Deterministic plan_vectorizer at 128, 256, 512, 1024 strokes vs. plan

Reports matched-reference native-render PSNR (mean, median, p10), Sobel edge L1 (focal sharpness),
validateDrawing 100% pass rate, JSON size, and warm CPU latency (mean, p95).
Generates compact <2MB visual review contact sheets for human painterliness inspection.
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


def compute_psnr(a_np, b_np):
    mse = float(np.mean((a_np - b_np) ** 2))
    return float(-10.0 * math.log10(mse + 1e-12))


def compute_edge_l1(a_np, b_np):
    ga = cv2.cvtColor((a_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gb = cv2.cvtColor((b_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    ea = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3))
    eb = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    return float(np.mean(np.abs(ea - eb)))


def render_docs_native(docs, svg2drawing_js, tmp_dir, size=256):
    """Render a batch of drawing.js v1 docs via proven --render-worker (validates every doc)."""
    proc = subprocess.Popen(
        ["node", str(svg2drawing_js), "--render-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    imgs = []
    valid, invalid = 0, 0
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"d_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png, "size": size}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            j = json.loads(line) if line else {"ok": False, "error": "EOF"}
            if j.get("ok"):
                valid += 1
                im = Image.open(out_png).convert("RGB")
                if im.size != (size, size):
                    im = im.resize((size, size), Image.Resampling.LANCZOS)
                imgs.append(im)
            else:
                invalid += 1
                print(f"  INVALID doc {i}: {j.get('error')}", flush=True)
                imgs.append(Image.new("RGB", (size, size), (0, 0, 0)))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs, {"valid": valid, "invalid": invalid}


def summarize(psnrs, edges, times, sizes_kb, val_stats, n_strokes_list):
    return {
        "n": len(psnrs),
        "psnr_mean": round(float(np.mean(psnrs)), 2),
        "psnr_median": round(float(np.median(psnrs)), 2),
        "psnr_p10": round(float(np.percentile(psnrs, 10)), 2),
        "edge_l1_mean": round(float(np.mean(edges)), 4),
        "cpu_time_mean_s": round(float(np.mean(times)), 3) if times else 0.0,
        "cpu_time_p95_s": round(float(np.percentile(times, 95)), 3) if times else 0.0,
        "strokes_mean": round(float(np.mean(n_strokes_list)), 1),
        "json_kb_mean": round(float(np.mean(sizes_kb)), 1),
        "valid_docs": val_stats["valid"],
        "invalid_docs": val_stats["invalid"],
    }


def make_sheet(rows_imgs, col_labels, out_jpg, tile=160, pad=6, lbl_h=22):
    nrows = len(rows_imgs)
    ncols = len(col_labels)
    sheet = Image.new("RGB", (ncols * (tile + pad) + pad, lbl_h + nrows * (tile + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for c, cl in enumerate(col_labels):
        draw.text((pad + c * (tile + pad) + 4, 4), cl[:24], fill=(235, 235, 240))
    for r in range(nrows):
        y0 = lbl_h + pad + r * (tile + pad)
        for c, im in enumerate(rows_imgs[r]):
            x0 = pad + c * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0))
    sheet.save(out_jpg, format="JPEG", quality=86, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--plans-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--budgets", default="128,256,512,1024")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = [int(x) for x in args.budgets.split(",")]

    # 1. Load N_val held-out validation artworks + their existing dataset drawings
    print(f"step 1/4 | Loading {args.n_val} held-out validation artworks...", flush=True)
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    val_ids = {str(r) for r, sp in zip(stbl["id"].to_pylist(), stbl["split"].to_pylist()) if sp == "val"}
    idx_tbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx = {str(r): (int(o), int(l)) for r, o, l in zip(idx_tbl["id"].to_pylist(), idx_tbl["offset"].to_pylist(), idx_tbl["length"].to_pylist())}

    val_items = []
    pf = pq.ParquetFile(args.train_parquet)
    for rg in range(pf.num_row_groups):
        if len(val_items) >= args.n_val:
            break
        tbl = pf.read_row_group(rg, columns=["id", "drawing_json"])
        for rid, djson in zip(tbl["id"].to_pylist(), tbl["drawing_json"].to_pylist()):
            srid = str(rid)
            if srid in val_ids and srid in img_idx and djson:
                val_items.append((srid, json.loads(djson)))
                if len(val_items) >= args.n_val:
                    break

    fd = os.open(args.img_bin, os.O_RDONLY)
    val_pils, val_nps, orig_docs = [], [], []
    for rid, doc in val_items:
        off, ln = img_idx[rid]
        raw = os.pread(fd, ln, off)
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        val_pils.append(im)
        val_nps.append(np.asarray(im, dtype=np.float32) / 255.0)
        orig_docs.append(doc)
    os.close(fd)

    # Render existing dataset drawings via native drawing.js for matched-reference baseline
    print("step 2/4 | Rendering dataset SAM-GPU drawings & running vectorizer frontier on val originals...", flush=True)
    report = {"n_val": len(val_pils), "val_originals": {}, "generated_plans": {}}

    with tempfile.TemporaryDirectory() as td:
        orig_renders, orig_val = render_docs_native(orig_docs, args.svg2drawing, td)
    orig_psnrs = [compute_psnr(val_nps[i], np.asarray(orig_renders[i], dtype=np.float32) / 255.0) for i in range(len(val_nps))]
    orig_edges = [compute_edge_l1(val_nps[i], np.asarray(orig_renders[i], dtype=np.float32) / 255.0) for i in range(len(val_nps))]
    orig_kb = [len(json.dumps(d)) / 1024.0 for d in orig_docs]
    orig_ns = [len(d.get("strokes", [])) for d in orig_docs]
    report["val_originals"]["dataset_sam_gpu"] = summarize(orig_psnrs, orig_edges, [], orig_kb, orig_val, orig_ns)
    print(f"  dataset_sam_gpu | {report['val_originals']['dataset_sam_gpu']}", flush=True)

    # Warmup vectorizer once
    _, _ = vectorize_image(val_nps[0], VectorizerConfig(target_strokes=256))

    val_renders_by_b = {}
    for b in budgets:
        docs_b, times_b, kb_b, ns_b = [], [], [], []
        cfg = VectorizerConfig(target_strokes=b)
        for i, arr in enumerate(val_nps):
            doc, st = vectorize_image(arr, cfg)
            docs_b.append(doc)
            times_b.append(st["time_s"])
            kb_b.append(len(json.dumps(doc)) / 1024.0)
            ns_b.append(st["n_strokes"])
        with tempfile.TemporaryDirectory() as td:
            renders_b, val_st = render_docs_native(docs_b, args.svg2drawing, td)
        psnrs_b = [compute_psnr(val_nps[i], np.asarray(renders_b[i], dtype=np.float32) / 255.0) for i in range(len(val_nps))]
        edges_b = [compute_edge_l1(val_nps[i], np.asarray(renders_b[i], dtype=np.float32) / 255.0) for i in range(len(val_nps))]
        report["val_originals"][f"det_{b}"] = summarize(psnrs_b, edges_b, times_b, kb_b, val_st, ns_b)
        val_renders_by_b[b] = renders_b
        print(f"  val det_{b} | {report['val_originals'][f'det_{b}']}", flush=True)

    # Contact sheet for 12 val originals: [Orig | Dataset SAM-GPU | det_128 | det_256 | det_512 | det_1024]
    sel_idx = np.linspace(0, len(val_pils) - 1, min(12, len(val_pils)), dtype=int).tolist()
    val_rows = []
    for idx in sel_idx:
        row = [val_pils[idx], orig_renders[idx]] + [val_renders_by_b[b][idx] for b in budgets]
        val_rows.append(row)
    make_sheet(
        val_rows,
        ["Original (val)", "Dataset SAM-GPU"] + [f"Det-{b}" for b in budgets],
        out_dir / "exp1_val_originals_frontier.jpg",
        tile=160,
    )

    # 3. Evaluate on generated Stage-1 plans (if provided)
    if args.plans_dir and Path(args.plans_dir).exists():
        plan_paths = sorted(Path(args.plans_dir).glob("*.png"))
        print(f"step 3/4 | Running vectorizer frontier on {len(plan_paths)} generated Stage-1 plans...", flush=True)
        plan_pils = [Image.open(p).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS) for p in plan_paths]
        plan_nps = [np.asarray(im, dtype=np.float32) / 255.0 for im in plan_pils]
        plan_renders_by_b = {}
        for b in budgets:
            docs_b, times_b, kb_b, ns_b = [], [], [], []
            cfg = VectorizerConfig(target_strokes=b)
            for arr in plan_nps:
                doc, st = vectorize_image(arr, cfg)
                docs_b.append(doc)
                times_b.append(st["time_s"])
                kb_b.append(len(json.dumps(doc)) / 1024.0)
                ns_b.append(st["n_strokes"])
            with tempfile.TemporaryDirectory() as td:
                renders_b, val_st = render_docs_native(docs_b, args.svg2drawing, td)
            psnrs_b = [compute_psnr(plan_nps[i], np.asarray(renders_b[i], dtype=np.float32) / 255.0) for i in range(len(plan_nps))]
            edges_b = [compute_edge_l1(plan_nps[i], np.asarray(renders_b[i], dtype=np.float32) / 255.0) for i in range(len(plan_nps))]
            report["generated_plans"][f"det_{b}"] = summarize(psnrs_b, edges_b, times_b, kb_b, val_st, ns_b)
            plan_renders_by_b[b] = renders_b
            print(f"  plans det_{b} | {report['generated_plans'][f'det_{b}']}", flush=True)

        sel_p = np.linspace(0, len(plan_pils) - 1, min(12, len(plan_pils)), dtype=int).tolist()
        plan_rows = [[plan_pils[i]] + [plan_renders_by_b[b][i] for b in budgets] for i in sel_p]
        make_sheet(
            plan_rows,
            ["Stage-1 Plan"] + [f"Det-{b}" for b in budgets],
            out_dir / "exp1_plans_frontier.jpg",
            tile=160,
        )

    print("step 4/4 | Writing exp1_report.json...", flush=True)
    (out_dir / "exp1_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
