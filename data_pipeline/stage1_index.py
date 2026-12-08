"""
Stage 1A: Stream huggan/wikiart (81,444 works), filter out abstract/nude/extreme-aspect/tiny images,
score all remaining works with batched SigLIP 2 painterly-media margin on V100, and write 16 balanced
Parquet input shards (12,000 paintings total) for Stage 1B v4 inverse rendering.
"""
import argparse
import io
import json
import time
from collections import Counter, defaultdict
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
]
MEDIA_NEG_PROMPTS = [
    "a black and white photograph",
    "a marble or bronze sculpture",
    "a black and white etching or woodcut engraving print",
    "ceramic pottery or decorative furniture",
    "a technical diagram or text page",
    "a monochrome lithograph or stippled print",
]

EXCLUDED_GENRES = {"abstract_painting", "nude_painting"}

# Soft genre caps so scenic/painterly subjects dominate the 12,000 pilot
GENRE_CAPS = {
    "landscape": 3600,
    "cityscape": 2000,
    "still_life": 1800,
    "genre_painting": 2000,
    "illustration": 1200,
    "sketch_and_study": 1000,
    "portrait": 1600,
    "religious_painting": 600,
    "Unknown Genre": 800,
}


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
    ap.add_argument("--target-count", type=int, default=12000)
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--min-media-margin", type=float, default=0.055)
    ap.add_argument("--max-scan", type=int, default=82000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    model_dtype = torch.float32 if (device == "cpu" or is_volta) else torch.float16
    print(f"Stage 1A Indexer on {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}) dtype={model_dtype}", flush=True)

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
    kept_by_genre = defaultdict(list)
    buf_imgs, buf_meta = [], []

    def flush_batch():
        if not buf_imgs:
            return
        margins = score_batch(sig_proc, sig_model, model_dtype, device, media_feats, buf_imgs)
        for im, meta, m in zip(buf_imgs, buf_meta, margins):
            if m < args.min_media_margin:
                stats["drop_media_margin"] += 1
                continue
            g = meta["genre"]
            # Encode square 400x400 PNG bytes (proportion-preserving center crop)
            sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            sq.save(bio, format="PNG", optimize=False)
            kept_by_genre[g].append({
                "id": f"wa_{meta['wikiart_idx']:06d}",
                "wikiart_idx": meta["wikiart_idx"],
                "artist": meta["artist"],
                "genre": g,
                "style": meta["style"],
                "media_margin": round(float(m), 4),
                "image_png": bio.getvalue(),
            })
            stats["pass_media_margin"] += 1
        buf_imgs.clear()
        buf_meta.clear()

    # Stop early once we have plenty of high-margin candidates across all capped genres
    # (oversample ~1.6x so we can pick the very cleanest media_margin works per genre)
    target_pool = int(args.target_count * 1.65)

    for idx, r in enumerate(ds):
        if idx >= args.max_scan:
            break
        stats["scanned"] += 1
        g_id = r.get("genre")
        g_name = genre_names[g_id] if (isinstance(g_id, int) and g_id < len(genre_names)) else str(g_id)
        if g_name in EXCLUDED_GENRES:
            stats["drop_genre"] += 1
            continue
        cap = GENRE_CAPS.get(g_name, 800)
        # Once a genre already has 1.7x its cap in pool, skip encoding more of it
        if len(kept_by_genre[g_name]) >= int(cap * 1.7):
            stats["skip_genre_full"] += 1
            continue

        img = r["image"]
        w, h = img.size
        if min(w, h) < 256:
            stats["drop_small"] += 1
            continue
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 1.75:
            stats["drop_aspect"] += 1
            continue

        s_id = r.get("style")
        s_name = style_names[s_id] if (isinstance(s_id, int) and s_id < len(style_names)) else str(s_id)
        a_id = r.get("artist")
        a_name = artist_names[a_id] if (isinstance(a_id, int) and a_id < len(artist_names)) else str(a_id)

        buf_imgs.append(img.convert("RGB"))
        buf_meta.append({"wikiart_idx": idx, "artist": a_name, "genre": g_name, "style": s_name})
        if len(buf_imgs) >= args.batch_size:
            flush_batch()
            total_pool = sum(len(v) for v in kept_by_genre.values())
            if stats["scanned"] % 2500 == 0:
                dt = time.perf_counter() - t0
                print(f"Scanned {stats['scanned']} ({dt:.1f}s) | pool={total_pool} | genres={ {k: len(v) for k, v in kept_by_genre.items()} }", flush=True)
            if total_pool >= target_pool and all(
                len(kept_by_genre[g]) >= min(GENRE_CAPS[g], 900)
                for g in ("landscape", "cityscape", "still_life", "genre_painting")
            ):
                break

    flush_batch()

    # Select top media_margin works per genre up to GENRE_CAPS, then top-up to target_count
    selected = []
    leftover = []
    for g, items in kept_by_genre.items():
        items.sort(key=lambda x: -x["media_margin"])
        cap = GENRE_CAPS.get(g, 800)
        selected.extend(items[:cap])
        leftover.extend(items[cap:])

    if len(selected) > args.target_count:
        # Proportionally trim while preserving genre balance
        rng = np.random.default_rng(42)
        # Keep highest media_margin overall if over target
        selected.sort(key=lambda x: -x["media_margin"])
        selected = selected[: args.target_count]
    elif len(selected) < args.target_count and leftover:
        leftover.sort(key=lambda x: -x["media_margin"])
        selected.extend(leftover[: args.target_count - len(selected)])

    # Deterministic shuffle so every shard gets an even genre/style mix
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(selected))
    selected = [selected[i] for i in order]

    # Save visual sanity-check grids (top 24 + borderline lowest-margin 24 of selected)
    by_margin = sorted(selected, key=lambda x: -x["media_margin"])
    save_preview_grid(by_margin[:24], out_dir / "index_top24_preview.png")
    save_preview_grid(by_margin[-24:], out_dir / "index_borderline24_preview.png")

    # Write sharded Parquet files
    shard_size = (len(selected) + args.num_shards - 1) // args.num_shards
    shard_counts = []
    for s_idx in range(args.num_shards):
        chunk = selected[s_idx * shard_size : (s_idx + 1) * shard_size]
        if not chunk:
            continue
        p_path = inputs_dir / f"shard_{s_idx:02d}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk), p_path, compression="zstd")
        shard_counts.append({"shard": s_idx, "count": len(chunk), "path": str(p_path)})

    genre_dist = Counter(x["genre"] for x in selected)
    style_dist = Counter(x["style"] for x in selected)
    margins_sel = [x["media_margin"] for x in selected]
    summary = {
        "total_selected": len(selected),
        "num_shards": len(shard_counts),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "scan_stats": dict(stats),
        "media_margin_min": round(float(min(margins_sel)), 4) if margins_sel else 0.0,
        "media_margin_median": round(float(np.median(margins_sel)), 4) if margins_sel else 0.0,
        "media_margin_max": round(float(max(margins_sel)), 4) if margins_sel else 0.0,
        "genre_counts": dict(genre_dist.most_common()),
        "top_styles": dict(style_dist.most_common(15)),
        "shards": shard_counts,
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("STAGE 1A SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
