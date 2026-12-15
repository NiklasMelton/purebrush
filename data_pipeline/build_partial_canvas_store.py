"""
Build Pass-2 Iterative Residual Refiner training store from paintgpt_real_v3_train.parquet:
  For each real painting:
    1. Splits drawing.js strokes into:
         - base_strokes (simulated Pass-1 canvas C1: L0 + most large L1 with slight realistic jitter + 25% coarse L2)
         - residual_strokes (exact Pass-2 target: small focal L1 polygons + dropped medium L1 + 75% L2 detail/liners)
    2. Renders base_strokes in parallel across N persistent Node svg2drawing.mjs workers into 256x256 JPEG.
    3. Writes:
         - <out_dir>/partial_img256.bin         (flat JPEG store, zero-RAM random access via Img256Store)
         - <out_dir>/partial_img256_idx.parquet (id, offset, length)
         - <out_dir>/refiner_v1_train.parquet   (id, caption_short, caption_medium, caption_detailed, drawing_json)
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq


def _jitter_stroke(s, rng, sigma=0.6):
    pts = s.get("points", [])
    if not pts:
        return s
    out = dict(s)
    dx = float(rng.normal(0.0, sigma))
    dy = float(rng.normal(0.0, sigma))
    out["points"] = [
        [round(max(0.0, min(100.0, float(p[0]) + dx)), 1), round(max(0.0, min(100.0, float(p[1]) + dy)), 1)]
        for p in pts
    ]
    return out


def split_base_and_residual(doc, rng):
    """Split a full v4 drawing.js doc into (base_doc, residual_doc) for Pass-2 Refiner training."""
    strokes = doc.get("strokes", [])
    base_strokes = []
    res_l1 = []
    res_l2 = []

    for s in strokes:
        layer = int(s.get("layer", 0))
        pts = s.get("points", [])
        if not pts:
            continue

        if layer == 0:
            base_strokes.append(s)
        elif layer == 1:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bbox_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if bbox_area < 225.0:
                # Small focal foreground object: 80% held out for Pass-2 Refiner!
                if rng.random() < 0.80:
                    res_l1.append(s)
                else:
                    base_strokes.append(_jitter_stroke(s, rng, 0.5) if rng.random() < 0.5 else s)
            else:
                # Medium/large polygon: 88% in Pass-1 base (with mild jitter), 12% held out for Pass-2
                if rng.random() < 0.12:
                    res_l1.append(s)
                else:
                    base_strokes.append(_jitter_stroke(s, rng, 0.65) if rng.random() < 0.5 else s)
        else:
            w = int(s.get("weight", 1))
            if w >= 3 and rng.random() < 0.25:
                base_strokes.append(s)
            else:
                res_l2.append(s)

    # Guarantee residual is non-empty and fits comfortably inside max_seq_len=2048 (~85-110 strokes max)
    if not res_l1 and not res_l2 and len(base_strokes) > 4:
        res_l1.append(base_strokes.pop())

    # Prioritize small focal L1 polygons (up to 40) + fine L2 brushwork (up to 96)
    res_strokes = res_l1[:40] + res_l2[:96]
    base_doc = {"version": 1, "strokes": base_strokes}
    res_doc = {"version": 1, "strokes": res_strokes}
    return base_doc, res_doc


class NodeWorker:
    def __init__(self, svg2drawing_mjs, tmp_png_path):
        self.tmp_png = str(tmp_png_path)
        self.proc = subprocess.Popen(
            ["node", str(svg2drawing_mjs), "--render-worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )

    def render_jpeg_256(self, doc, quality=88):
        self.proc.stdin.write(json.dumps({"doc": doc, "out_png": self.tmp_png}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Node render worker exited unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Render error: {resp}")
        im = Image.open(self.tmp_png).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", default="/dev/shm")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir) / f"partial_ren_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(args.parquet)
    total_rows = pf.metadata.num_rows
    if args.max_rows > 0:
        total_rows = min(total_rows, args.max_rows)
    print(f"Building Pass-2 partial canvas store for {total_rows:,} paintings using {args.workers} Node workers...", flush=True)

    workers = [NodeWorker(args.svg2drawing, tmp_dir / f"w_{i}.png") for i in range(args.workers)]

    bin_path = out_dir / "partial_img256.bin"
    idx_path = out_dir / "partial_img256_idx.parquet"
    ref_pq_path = out_dir / "refiner_v1_train.parquet"

    ref_schema = pa.schema([
        ("id", pa.string()),
        ("caption_short", pa.string()),
        ("caption_medium", pa.string()),
        ("caption_detailed", pa.string()),
        ("drawing_json", pa.string()),
    ])
    pq_writer = pq.ParquetWriter(ref_pq_path, ref_schema, compression="zstd")

    idx_ids, idx_offs, idx_lens = [], [], []
    offset = 0
    done = 0
    t0 = time.perf_counter()

    def _render_chunk(worker_id, chunk_items):
        w = workers[worker_id]
        out_bytes = []
        for base_doc in chunk_items:
            out_bytes.append(w.render_jpeg_256(base_doc))
        return out_bytes

    cols = ["id", "caption_short", "caption_medium", "caption_detailed", "drawing_json"]
    try:
        with open(bin_path, "wb") as bf, ThreadPoolExecutor(max_workers=args.workers) as ex:
            for batch in pf.iter_batches(batch_size=1024, columns=cols):
                rows = batch.to_pylist()
                if done + len(rows) > total_rows:
                    rows = rows[: total_rows - done]
                if not rows:
                    break

                base_docs = []
                res_jsons = []
                for local_i, r in enumerate(rows):
                    rng = np.random.default_rng(1000003 + (done + local_i) * 7919)
                    doc = json.loads(r["drawing_json"])
                    b_doc, res_doc = split_base_and_residual(doc, rng)
                    base_docs.append(b_doc)
                    res_jsons.append(json.dumps(res_doc, separators=(",", ":")))

                # Partition across workers in parallel
                n_w = args.workers
                slices = [base_docs[i::n_w] for i in range(n_w)]
                futs = [ex.submit(_render_chunk, i, slices[i]) for i in range(n_w)]
                rendered_slices = [f.result() for f in futs]

                # Reassemble in exact row order & write sequentially
                out_ids, out_cs, out_cm, out_cd, out_dj = [], [], [], [], []
                for idx_r, r in enumerate(rows):
                    jpeg_bytes = rendered_slices[idx_r % n_w][idx_r // n_w]
                    bf.write(jpeg_bytes)
                    blen = len(jpeg_bytes)
                    idx_ids.append(str(r["id"]))
                    idx_offs.append(offset)
                    idx_lens.append(blen)
                    offset += blen

                    out_ids.append(str(r["id"]))
                    out_cs.append(r["caption_short"])
                    out_cm.append(r["caption_medium"])
                    out_cd.append(r["caption_detailed"])
                    out_dj.append(res_jsons[idx_r])

                pq_writer.write_batch(pa.RecordBatch.from_arrays(
                    [
                        pa.array(out_ids, type=pa.string()),
                        pa.array(out_cs, type=pa.string()),
                        pa.array(out_cm, type=pa.string()),
                        pa.array(out_cd, type=pa.string()),
                        pa.array(out_dj, type=pa.string()),
                    ],
                    schema=ref_schema,
                ))
                done += len(rows)
                if done % 5120 == 0 or done == total_rows:
                    dt = time.perf_counter() - t0
                    rate = done / max(dt, 1e-6)
                    eta = (total_rows - done) / max(rate, 1e-6)
                    print(
                        f"sample {done}/{total_rows} | {rate:.1f} img/s | bin={offset/1e9:.2f}GB | eta={eta/60:.1f}m",
                        flush=True,
                    )
                if done >= total_rows:
                    break
    finally:
        pq_writer.close()
        for w in workers:
            w.close()
        try:
            for f in tmp_dir.glob("*"):
                f.unlink(missing_ok=True)
            tmp_dir.rmdir()
        except Exception:
            pass

    idx_tbl = pa.table({
        "id": pa.array(idx_ids, type=pa.string()),
        "offset": pa.array(idx_offs, type=pa.int64()),
        "length": pa.array(idx_lens, type=pa.int32()),
    })
    pq.write_table(idx_tbl, idx_path)
    print(
        f"DONE! Wrote {done:,} partial canvases ({offset/1e9:.2f} GB) to {bin_path} & {ref_pq_path} "
        f"in {(time.perf_counter()-t0)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
