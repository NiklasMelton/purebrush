"""
Stage 2 Merge: Combine Stage 1 + all completed Stage 2 captioned shards into a single clean
PaintGPT v2 training Parquet (deduplicated by id, no safe_for_village filter).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TRAIN_COLS = [
    "id", "source", "title", "artist", "medium", "genre", "style", "media_margin",
    "psnr", "siglip_cos", "mae_l01", "mae_final",
    "total_strokes", "total_points", "est_tokens",
    "caption_short", "caption_medium", "caption_detailed",
    "siglip_render_short_cos", "siglip_render_medium_cos",
    "drawing_json",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--stage1-parquet", default="")
    ap.add_argument("--out-parquet", required=True)
    args = ap.parse_args()

    rows = []
    seen = set()

    if args.stage1_parquet and Path(args.stage1_parquet).exists():
        s1_rows = pq.read_table(args.stage1_parquet).to_pylist()
        for r in s1_rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            rows.append({
                "id": str(r["id"]),
                "source": str(r.get("source") or "wikiart_s1"),
                "title": str(r.get("title") or ""),
                "artist": str(r.get("artist") or ""),
                "medium": f"{r.get('style','')} {r.get('genre','')}".replace("_", " ").strip(),
                "genre": str(r.get("genre") or ""),
                "style": str(r.get("style") or ""),
                "media_margin": float(r.get("media_margin", 0.0)),
                "psnr": float(r.get("psnr", 0.0)),
                "siglip_cos": float(r.get("siglip_cos", 0.0)),
                "mae_l01": float(r.get("mae_l01", 0.0)),
                "mae_final": float(r.get("mae_final", 0.0)),
                "total_strokes": int(r.get("total_strokes", 0)),
                "total_points": int(r.get("total_points", 0)),
                "est_tokens": int(r.get("est_tokens", 0)),
                "caption_short": str(r["caption_short"]),
                "caption_medium": str(r["caption_medium"]),
                "caption_detailed": str(r["caption_detailed"]),
                "siglip_render_short_cos": float(r.get("siglip_render_short_cos", 0.0)),
                "siglip_render_medium_cos": float(r.get("siglip_render_medium_cos", 0.0)),
                "drawing_json": str(r["drawing_json"]),
            })
        print(f"Loaded {len(rows)} Stage 1 paintings", flush=True)

    cap_pqs = sorted((Path(args.stage2_dir) / "captions").glob("*/*_captioned.parquet"))
    print(f"Found {len(cap_pqs)} Stage 2 captioned shards", flush=True)
    for p in cap_pqs:
        for r in pq.read_table(p).to_pylist():
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            rows.append({k: r.get(k, "") for k in TRAIN_COLS})

    out_pq = Path(args.out_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp_pq, compression="zstd")
    tmp_pq.rename(out_pq)

    summary = {
        "total_train": len(rows),
        "out_parquet": str(out_pq),
        "out_parquet_mb": round(out_pq.stat().st_size / (1024**2), 2),
        "source_counts": dict(Counter(r["source"] for r in rows).most_common()),
        "genre_counts": dict(Counter(r["genre"] for r in rows).most_common(15)),
        "psnr_quantiles": [round(float(x), 2) for x in np.quantile([r["psnr"] for r in rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "siglip_recon_cos_quantiles": [round(float(x), 4) for x in np.quantile([r["siglip_cos"] for r in rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "siglip_render_medium_cos_quantiles": [round(float(x), 4) for x in np.quantile([r["siglip_render_medium_cos"] for r in rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
    }
    (out_pq.parent / "stage2_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("STAGE 2 MERGE COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
