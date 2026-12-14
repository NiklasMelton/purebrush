"""
Stage 3A-CPU: Fast 32-thread CPU-only fetcher for:
  1. The Met Open Access (`metmuseum/openaccess`, `primaryImageSmall` ~600-800px JPEGs)
  2. Remaining National Gallery of Art CC0 (`nga_objects.csv` + `nga_published_images.csv`, `!512,512` IIIF)
Applies strict metadata filtering, HSV color check, and 64-bit dHash dedup against Stage 1+2.
Writes 1,000-image raw shards to `stage3_real/raw_cpu/` (zero GPUs held during HTTP I/O!).
"""
import argparse
import csv
import io
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

PAINT_WORDS = ("painting", "watercolor", "gouache", "pastel", "drawing", "tempera", "miniature", "fresco", "hanging scroll", "handscroll", "screen", "album leaf")
REJECT_WORDS = ("photograph", "sculpture", "ceramic", "textile", "armor", "coin", "furniture", "jewelry", "glass", "metalwork", "engraving", "etching", "woodcut", "lithograph", "vessel", "pottery", "silver", "bronze", "jade", "print")


def compute_dhash64(pil_img):
    g = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return int(val)


def is_colorful_enough(pil_img, min_mean_sat=0.10, min_vivid_frac=0.10):
    sm = pil_img.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV")
    s = np.asarray(sm, dtype=np.float32)[..., 1] / 255.0
    return (float(s.mean()) >= min_mean_sat) and (float((s > 0.22).mean()) >= min_vivid_frac)


def obj_looks_painted(obj_name, dept):
    lo = f"{obj_name} {dept}".lower()
    if any(k in lo for k in REJECT_WORDS):
        if not any(k in lo for k in ("painting", "watercolor", "gouache", "tempera", "pastel")):
            return False
    return any(k in (obj_name or "").lower() for k in PAINT_WORDS)


def fetch_and_prep(args_tuple):
    url, meta = args_tuple
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PaintGPT-Research/1.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            im = Image.open(io.BytesIO(resp.read())).convert("RGB")
        w, h = im.size
        if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
            return None, "geom"
        if not is_colorful_enough(im):
            return None, "bw"
        dh = compute_dhash64(im)
        sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
        bio = io.BytesIO()
        sq.save(bio, format="PNG", optimize=False)
        out = dict(meta)
        out["dhash64"] = f"{dh:016x}"
        out["dhash_int"] = dh
        out["image_png"] = bio.getvalue()
        return out, "ok"
    except Exception:
        return None, "err"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--nga-cache-dir", required=True)
    ap.add_argument("--existing-dhash", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--shard-size", type=int, default=1000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Already COMPLETE: {out_dir}", flush=True)
        return

    seen_hashes = set()
    if args.existing_dhash and Path(args.existing_dhash).exists():
        seen_hashes.update(int(x) for x in np.load(args.existing_dhash).tolist())
    print(f"CPU Met+NGA fetcher loaded {len(seen_hashes)} existing dHashes", flush=True)

    t0 = time.perf_counter()
    stats = Counter()
    shard_buf = []
    shard_idx = 0

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"raw_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"raw_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"shard {shard_idx+1} | kept={stats['kept']} ({p_fin.name})", flush=True)
        shard_idx += 1
        shard_buf.clear()

    def run_downloads(label, cands):
        total = len(cands)
        print(f"=== Downloading {total} {label} candidates ({args.workers} threads) ===", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for b0 in range(0, total, 256):
                chunk = cands[b0 : b0 + 256]
                for row, status in pool.map(fetch_and_prep, chunk):
                    stats[f"{label}_{status}"] += 1
                    if status != "ok":
                        continue
                    dh = row.pop("dhash_int")
                    if dh in seen_hashes:
                        stats[f"{label}_dup"] += 1
                        continue
                    seen_hashes.add(dh)
                    shard_buf.append(row)
                    stats["kept"] += 1
                    stats[f"{label}_kept"] += 1
                    if len(shard_buf) >= args.shard_size:
                        write_shard()
                done = min(total, b0 + len(chunk))
                if done % 1024 == 0 or done == total:
                    print(f"[{label}] sample {done}/{total} | kept={stats[f'{label}_kept']} dup={stats[f'{label}_dup']} bw={stats[f'{label}_bw']} err={stats[f'{label}_err']} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 1. Remaining NGA painted/watercolor/drawing candidates FIRST (local cached CSVs -> instant start!)
    print("=== [1/2] Scanning remaining National Gallery of Art CC0 CSV ===", flush=True)
    nga_cache = Path(args.nga_cache_dir)
    obj_csv = nga_cache / "nga_objects.csv"
    img_csv = nga_cache / "nga_published_images.csv"
    if not obj_csv.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects.csv", obj_csv)
    if not img_csv.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/published_images.csv", img_csv)

    wanted_objs = {}
    with open(obj_csv, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            cls = (row.get("classification") or "").strip()
            med = (row.get("medium") or "").strip()
            if cls in ("Painting", "Drawing", "Watercolor", "Miniature") or (
                cls == "Index of American Design" and any(k in med.lower() for k in ("watercolor", "gouache", "oil"))
            ):
                if not any(k in med.lower() for k in ("etching", "engraving", "woodcut", "lithograph", "photograph")):
                    wanted_objs[row["objectid"]] = {
                        "title": (row.get("title") or "").strip()[:180],
                        "artist": (row.get("attribution") or "").strip()[:100],
                        "medium": med[:120] or cls,
                        "genre": cls.lower(),
                        "style": (row.get("displaydate") or "").strip()[:40],
                    }

    seen_oid = set()
    all_nga = []
    with open(img_csv, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            oid = row.get("depictstmsobjectid")
            if oid not in wanted_objs or oid in seen_oid:
                continue
            iiif = (row.get("iiifurl") or "").strip()
            if not iiif or row.get("viewtype") not in ("primary", ""):
                continue
            seen_oid.add(oid)
            m = dict(wanted_objs[oid])
            m["id"] = f"nga_{oid}"
            m["source"] = "nga_ext"
            all_nga.append((f"{iiif}/full/!512,512/0/default.jpg", m))

    nga_rest = all_nga[16000:]
    print(f"NGA total painted={len(all_nga)}, remaining after Stage 2 (16k)={len(nga_rest)}", flush=True)
    if nga_rest:
        run_downloads("nga_ext", nga_rest)

    # 2. Met public-domain paintings/drawings/watercolors via Parquet column projection (skips embedded image bytes!)
    print("=== [2/2] Scanning metmuseum/openaccess metadata (column-projected) ===", flush=True)
    met_cands = []
    try:
        met_cols = ["objectID", "isPublicDomain", "department", "objectName", "title", "culture", "period", "primaryImageSmall", "primaryImage"]
        ds_met = load_dataset("metmuseum/openaccess", split="train", streaming=True, columns=met_cols)
        for idx, r in enumerate(ds_met):
            if (idx + 1) % 50000 == 0:
                print(f"[met-meta] scanned {idx+1} rows, matched {len(met_cands)}", flush=True)
            if not r.get("isPublicDomain"):
                continue
            dept = str(r.get("department") or "")
            objn = str(r.get("objectName") or "")
            if not obj_looks_painted(objn, dept):
                continue
            url = str(r.get("primaryImageSmall") or r.get("primaryImage") or "").strip()
            if not url.startswith("http"):
                continue
            met_cands.append((url, {
                "id": f"met_{r.get('objectID', idx)}",
                "source": "met",
                "title": str(r.get("title") or "")[:180],
                "artist": "",
                "medium": f"{dept} {objn}".strip()[:120],
                "genre": (objn or "painting").lower()[:40],
                "style": str(r.get("culture") or r.get("period") or "met")[:40],
            }))
    except Exception as e:
        print(f"Met metadata scan note: {e}", flush=True)
    print(f"Met matched {len(met_cands)} public-domain painting/watercolor/drawing URLs", flush=True)
    if met_cands:
        run_downloads("met", met_cands)

    write_shard()
    summary = {
        "total_kept_raw": stats["kept"],
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
    }
    (out_dir / "fetch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("CPU MET+NGA FETCH COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
