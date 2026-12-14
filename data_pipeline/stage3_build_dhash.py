"""
Precompute 64-bit perceptual dHashes for all existing Stage 1 + Stage 2 input artworks
so Stage 3 indexers deduplicate cross-source overlaps in O(1).
"""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


def compute_dhash64(pil_img):
    g = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return int(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths = []
    for g in args.glob:
        paths.extend(sorted(Path("/").glob(g.lstrip("/"))))
    print(f"Computing dHash64 across {len(paths)} existing input shards...", flush=True)

    hashes = set()
    total = 0
    for idx, p in enumerate(paths):
        tbl = pq.read_table(p, columns=["image_png"])
        for b in tbl["image_png"].to_pylist():
            im = Image.open(io.BytesIO(b))
            hashes.add(compute_dhash64(im))
            total += 1
        if (idx + 1) % 10 == 0 or (idx + 1) == len(paths):
            print(f"shard {idx+1}/{len(paths)} | scanned={total} unique_hashes={len(hashes)}", flush=True)

    arr = np.array(sorted(hashes), dtype=np.uint64)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, arr)
    print(f"Saved {len(arr)} unique dHash64 values to {out_p}", flush=True)


if __name__ == "__main__":
    main()
