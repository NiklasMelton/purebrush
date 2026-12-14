"""
Stage 3A-GPU-Filter: Fast 2-minute SigLIP 2 painterly-media filter over CPU-fetched Met + NGA raw shards.
Writes clean 1,000-image shards into stage3_real/sources/met_nga_ext/met_nga_ext_XXX.parquet.
"""
import argparse
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage3_index import precompute_media_text_feats, score_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-media-margin", type=float, default=0.040)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--shard-size", type=int, default=1000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Already COMPLETE: {out_dir}", flush=True)
        return

    raw_pqs = sorted(Path(args.raw_dir).glob("raw_*.parquet"))
    print(f"Filtering {len(raw_pqs)} raw Met+NGA shards with SigLIP 2...", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    model_dtype = torch.float32 if (device == "cpu" or is_volta) else torch.float16

    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
    media_feats = precompute_media_text_feats(sig_proc, sig_model, device)

    t0 = time.perf_counter()
    stats = Counter()
    shard_buf = []
    shard_idx = 0

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"met_nga_ext_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"met_nga_ext_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"shard {shard_idx+1} | kept={stats['kept']} ({p_fin.name})", flush=True)
        shard_idx += 1
        shard_buf.clear()

    for r_i, pq_p in enumerate(raw_pqs):
        rows = pq.read_table(pq_p).to_pylist()
        for b0 in range(0, len(rows), args.batch_size):
            chunk = rows[b0 : b0 + args.batch_size]
            imgs = [Image.open(io.BytesIO(r["image_png"])).convert("RGB") for r in chunk]
            margins = score_batch(sig_proc, sig_model, model_dtype, device, media_feats, imgs)
            for r, m in zip(chunk, margins):
                stats["scored"] += 1
                if m < args.min_media_margin:
                    stats["drop_margin"] += 1
                    continue
                r["media_margin"] = round(float(m), 4)
                shard_buf.append(r)
                stats["kept"] += 1
                stats[f"kept_{r['source']}"] += 1
                if len(shard_buf) >= args.shard_size:
                    write_shard()
        print(f"shard {r_i+1}/{len(raw_pqs)} | scored={stats['scored']} kept={stats['kept']}", flush=True)

    write_shard()
    summary = {
        "source": "met_nga_ext",
        "total_kept": stats["kept"],
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("MET+NGA SIGLIP FILTER COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
