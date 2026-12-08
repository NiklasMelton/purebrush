"""
Stage 1C Merge: Combine all 16 captioned shards into a single clean PaintGPT training Parquet
(filtering to safe_for_village == True) and emit dataset_summary.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", required=True)
    args = ap.parse_args()

    base = Path(args.stage1_dir)
    cap_pqs = sorted((base / "captions").glob("shard_*/shard_*_captioned.parquet"))
    assert len(cap_pqs) == 16, f"Expected 16 captioned shards, found {len(cap_pqs)}"

    tables = [pq.read_table(p) for p in cap_pqs]
    full = pa.concat_tables(tables)
    rows = full.to_pylist()

    safe_rows = [r for r in rows if r.get("safe_for_village", True)]
    unsafe_n = len(rows) - len(safe_rows)

    # Write training Parquet (without heavy rendered_png bytes for fast dataloader streaming)
    # AND keep full-with-png Parquet for eval/inspection
    train_cols = [
        "id", "wikiart_idx", "artist", "genre", "style", "media_margin",
        "psnr", "siglip_cos", "mae_l01", "mae_final",
        "total_strokes", "total_points", "est_tokens",
        "caption_short", "caption_medium", "caption_detailed",
        "siglip_render_short_cos", "siglip_render_medium_cos",
        "drawing_json",
    ]
    train_rows = [{k: r[k] for k in train_cols} for r in safe_rows]

    train_pq = base / "paintgpt_wikiart_v1_train.parquet"
    pq.write_table(pa.Table.from_pylist(train_rows), train_pq, compression="zstd")

    summary = {
        "total_captioned": len(rows),
        "total_safe_train": len(safe_rows),
        "dropped_unsafe": unsafe_n,
        "train_parquet": str(train_pq),
        "train_parquet_mb": round(train_pq.stat().st_size / (1024**2), 2),
        "genre_counts": dict(Counter(r["genre"] for r in safe_rows).most_common()),
        "top_styles": dict(Counter(r["style"] for r in safe_rows).most_common(12)),
        "psnr_quantiles": [round(float(x), 2) for x in np.quantile([r["psnr"] for r in safe_rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "siglip_recon_cos_quantiles": [round(float(x), 4) for x in np.quantile([r["siglip_cos"] for r in safe_rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "siglip_render_medium_cos_quantiles": [round(float(x), 4) for x in np.quantile([r["siglip_render_medium_cos"] for r in safe_rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "est_tokens_quantiles": [int(x) for x in np.quantile([r["est_tokens"] for r in safe_rows], [0.1, 0.25, 0.5, 0.75, 0.9])],
        "sample_captions": [
            {
                "id": r["id"],
                "genre": r["genre"],
                "style": r["style"],
                "psnr": r["psnr"],
                "cos_recon": r["siglip_cos"],
                "cos_txt": r["siglip_render_medium_cos"],
                "short": r["caption_short"],
                "medium": r["caption_medium"],
                "detailed": r["caption_detailed"],
            }
            for r in safe_rows[:10]
        ],
    }
    (base / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DATASET MERGE COMPLETE:", json.dumps({k: v for k, v in summary.items() if k != "sample_captions"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
