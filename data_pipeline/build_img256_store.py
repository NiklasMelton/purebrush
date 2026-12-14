"""
Build a compact, zero-RAM random-access 256x256 JPEG image store for all 225,806 real artworks
in paintgpt_real_v3_train.parquet so Dual-Mode PaintGPT can run synchronized data augmentation
(flip / zoom / shift / HSV jitter) + on-the-fly SigLIP 2 16x16 spatial patch encoding!

Outputs:
  - <out_dir>/orig_img256.bin         (flat concatenated 256x256 JPEG bytes, ~2.8 GB)
  - <out_dir>/orig_img256_idx.parquet (columns: id, offset, length)
"""
import argparse
import glob
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def _encode_one(args):
    rid, raw_bytes = args
    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92, optimize=False)
    return rid, buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("Loading target IDs from train parquet...", flush=True)
    id_tbl = pq.read_table(args.train_parquet, columns=["id"])
    target_ids = set(str(x) for x in id_tbl.column("id").to_pylist())
    print(f"Target IDs: {len(target_ids):,}", flush=True)

    base = Path(args.base_dir)
    shards = sorted(
        glob.glob(str(base / "stage1_wikiart/inputs/*.parquet"))
        + glob.glob(str(base / "stage2_real/sources/*/*.parquet"))
        + glob.glob(str(base / "stage3_real/sources/*/*.parquet"))
    )
    print(f"Found {len(shards)} source image shards", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_tmp = out_dir / "orig_img256.bin.tmp"
    idx_tmp = out_dir / "orig_img256_idx.parquet.tmp"

    seen = set()
    ids_out, offs_out, lens_out = [], [], []
    offset = 0

    with open(bin_tmp, "wb", buffering=8 * 1024 * 1024) as f_bin, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s_idx, sp in enumerate(shards, 1):
            pf = pq.ParquetFile(sp)
            cols = pf.schema.names
            img_col = next((c for c in ("image_png", "image_bytes", "png_bytes", "image") if c in cols), None)
            if img_col is None or "id" not in cols:
                continue

            todo = []
            for batch in pf.iter_batches(batch_size=1024, columns=["id", img_col]):
                bids = batch.column(0).to_pylist()
                bimgs = batch.column(1).to_pylist()
                for rid, raw in zip(bids, bimgs):
                    rid_s = str(rid)
                    if rid_s in target_ids and rid_s not in seen and raw is not None:
                        if isinstance(raw, dict) and "bytes" in raw:
                            raw = raw["bytes"]
                        seen.add(rid_s)
                        todo.append((rid_s, raw))

            if todo:
                for rid_s, jpg in pool.map(_encode_one, todo, chunksize=32):
                    f_bin.write(jpg)
                    n = len(jpg)
                    ids_out.append(rid_s)
                    offs_out.append(offset)
                    lens_out.append(n)
                    offset += n

            if s_idx % 10 == 0 or s_idx == len(shards):
                dt = time.perf_counter() - t0
                print(
                    f"shard {s_idx}/{len(shards)} | matched={len(seen):,}/{len(target_ids):,} ({100.0*len(seen)/len(target_ids):.2f}%) | size={offset/(1024**3):.2f} GB | {dt:.1f}s",
                    flush=True,
                )

    tbl = pa.table({
        "id": pa.array(ids_out, type=pa.string()),
        "offset": pa.array(offs_out, type=pa.int64()),
        "length": pa.array(lens_out, type=pa.int32()),
    })
    pq.write_table(tbl, idx_tmp, compression="zstd")
    os.replace(bin_tmp, out_dir / "orig_img256.bin")
    os.replace(idx_tmp, out_dir / "orig_img256_idx.parquet")
    print(f"DONE! Saved {len(ids_out):,}/{len(target_ids):,} images ({offset/(1024**3):.2f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
