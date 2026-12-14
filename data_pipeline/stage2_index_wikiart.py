"""
Stage 2A-1: Expanded WikiArt Indexer (Real Artworks Only, No Genre Caps, Includes Nude Studies).
  - Streams huggan/wikiart (81,444 works)
  - Excludes IDs already indexed in Stage 1 (zero overlap)
  - Drops only abstract_painting (keeps nude_painting and all figurative/scenic genres)
  - Filters by SigLIP 2 painterly/illustration media_margin >= 0.035 (relaxed from 0.055)
  - Writes 1,000-image zstd Parquet shards in unified Stage 2 schema.
"""
import argparse
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

MEDIA_POS_PROMPTS = [
    "an oil painting on canvas with visible brushstrokes",
    "a watercolor or gouache painting on paper",
    "an acrylic or tempera painting of a scene",
    "a pastel or colored chalk painting",
    "an ink wash or expressive brushed sketch",
    "a colorful vintage storybook illustration painted in watercolor or gouache",
]
MEDIA_NEG_PROMPTS = [
    "a black and white photograph",
    "a color photograph of real life",
    "a marble or bronze sculpture",
    "a black and white etching or woodcut engraving print",
    "ceramic pottery or decorative furniture",
    "a technical diagram or text page",
    "a monochrome lithograph or stippled print",
    "flat digital vector clipart",
]

EXCLUDED_GENRES = {"abstract_painting"}


@torch.inference_mode()
def precompute_media_text_feats(proc, model, device):
    all_texts = MEDIA_POS_PROMPTS + MEDIA_NEG_PROMPTS
    inp = proc(text=all_texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    feats = model.get_text_features(input_ids=inp["input_ids"])
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats.float()
    return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)


@torch.inference_mode()
def score_batch(proc, model, dtype, device, media_feats, pil_imgs):
    inputs = proc(images=pil_imgs, return_tensors="pt").to(device)
    feats = model.get_image_features(pixel_values=inputs["pixel_values"].to(dtype))
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats.float()
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    sims = (feats @ media_feats.T).cpu().numpy()
    n_pos = len(MEDIA_POS_PROMPTS)
    margins = sims[:, :n_pos].max(axis=1) - sims[:, n_pos:].max(axis=1)
    return margins.tolist()


def save_preview_grid(items, out_path, cols=6):
    if not items:
        return
    tile = 192
    rows_n = (len(items) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows_n * (tile + 20)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        im = Image.open(io.BytesIO(it["image_png"])).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(im, (c * tile, r * (tile + 20) + 20))
        draw.text((c * tile + 4, r * (tile + 20) + 3), f"{it['genre'][:10]} {it['media_margin']:+.3f}", fill=(20, 20, 20))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--exclude-dir", default="", help="Stage 1 inputs/ dir to exclude already-indexed IDs")
    ap.add_argument("--max-keep", type=int, default=38000)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--min-media-margin", type=float, default=0.035)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Already COMPLETE: {out_dir}", flush=True)
        return

    exclude_ids = set()
    if args.exclude_dir and Path(args.exclude_dir).exists():
        for pp in sorted(Path(args.exclude_dir).glob("shard_*.parquet")):
            exclude_ids.update(pq.read_table(pp, columns=["id"])["id"].to_pylist())
    print(f"Loaded {len(exclude_ids)} excluded Stage-1 IDs", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    model_dtype = torch.float32 if (device == "cpu" or is_volta) else torch.float16
    print(f"Stage 2A-1 WikiArt Ext Indexer on {device} dtype={model_dtype}", flush=True)

    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
    media_feats = precompute_media_text_feats(sig_proc, sig_model, device)

    t0 = time.perf_counter()
    ds = load_dataset("huggan/wikiart", split="train", streaming=True)
    genre_names = ds.features["genre"].names if hasattr(ds.features.get("genre"), "names") else []
    style_names = ds.features["style"].names if hasattr(ds.features.get("style"), "names") else []
    artist_names = ds.features["artist"].names if hasattr(ds.features.get("artist"), "names") else []

    stats = Counter()
    shard_buf = []
    shard_idx = 0
    total_kept = 0
    preview_top = []
    preview_border = []
    genre_dist = Counter()
    style_dist = Counter()
    margins_all = []
    buf_imgs, buf_meta = [], []

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"wikiart_ext_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"wikiart_ext_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"Wrote {p_fin.name} ({len(shard_buf)} rows, total_kept={total_kept})", flush=True)
        shard_idx += 1
        shard_buf.clear()

    def flush_batch():
        nonlocal total_kept
        if not buf_imgs:
            return
        margins = score_batch(sig_proc, sig_model, model_dtype, device, media_feats, buf_imgs)
        for im, meta, m in zip(buf_imgs, buf_meta, margins):
            if total_kept >= args.max_keep:
                break
            if m < args.min_media_margin:
                stats["drop_media_margin"] += 1
                continue
            sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            sq.save(bio, format="PNG", optimize=False)
            row = {
                "id": meta["id"],
                "source": "wikiart_ext",
                "title": "",
                "artist": meta["artist"],
                "medium": f"{meta['style']} {meta['genre']}".replace("_", " "),
                "genre": meta["genre"],
                "style": meta["style"],
                "media_margin": round(float(m), 4),
                "image_png": bio.getvalue(),
            }
            shard_buf.append(row)
            total_kept += 1
            stats["kept"] += 1
            genre_dist[meta["genre"]] += 1
            style_dist[meta["style"]] += 1
            margins_all.append(float(m))
            if len(preview_top) < 24 and m >= 0.075:
                preview_top.append(row)
            elif len(preview_border) < 24 and m <= args.min_media_margin + 0.008:
                preview_border.append(row)
            if len(shard_buf) >= args.shard_size:
                write_shard()
        buf_imgs.clear()
        buf_meta.clear()

    for idx, r in enumerate(ds):
        if total_kept >= args.max_keep:
            break
        stats["scanned"] += 1
        item_id = f"wa_{idx:06d}"
        if item_id in exclude_ids:
            stats["skip_stage1_dup"] += 1
            continue
        g_id = r.get("genre")
        g_name = genre_names[g_id] if (isinstance(g_id, int) and g_id < len(genre_names)) else str(g_id)
        if g_name in EXCLUDED_GENRES:
            stats["drop_abstract"] += 1
            continue

        img = r["image"]
        w, h = img.size
        if min(w, h) < 256:
            stats["drop_small"] += 1
            continue
        if max(w, h) / max(1, min(w, h)) > 1.85:
            stats["drop_aspect"] += 1
            continue

        s_id = r.get("style")
        s_name = style_names[s_id] if (isinstance(s_id, int) and s_id < len(style_names)) else str(s_id)
        a_id = r.get("artist")
        a_name = artist_names[a_id] if (isinstance(a_id, int) and a_id < len(artist_names)) else str(a_id)

        buf_imgs.append(img.convert("RGB"))
        buf_meta.append({"id": item_id, "artist": a_name, "genre": g_name, "style": s_name})
        if len(buf_imgs) >= args.batch_size:
            flush_batch()
            if stats["scanned"] % 5000 == 0:
                dt = time.perf_counter() - t0
                print(f"Scanned {stats['scanned']} ({dt:.1f}s) | kept={total_kept} | drop_m={stats['drop_media_margin']}", flush=True)

    flush_batch()
    write_shard()

    save_preview_grid(preview_top, out_dir / "preview_top24.png")
    save_preview_grid(preview_border, out_dir / "preview_border24.png")

    summary = {
        "source": "wikiart_ext",
        "total_kept": total_kept,
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
        "media_margin_min": round(float(min(margins_all)), 4) if margins_all else 0.0,
        "media_margin_median": round(float(np.median(margins_all)), 4) if margins_all else 0.0,
        "genre_counts": dict(genre_dist.most_common()),
        "top_styles": dict(style_dist.most_common(15)),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("WIKIART_EXT COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
