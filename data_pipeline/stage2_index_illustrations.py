"""
Stage 2A-3: Vintage Storybook & Natural-History Illustration Indexer (Real Artworks Only).
Sources:
  1. `gigant/oldbookillustrations` (4,154 curated vintage book illustrations with rich titles/tags/subjects)
  2. `biglam/british-library-book-images` (61,548 19th-century book illustrations -> color-filtered + SigLIP 2)
Drops B&W engravings/woodcuts via HSV saturation gate + SigLIP 2 colorful illustration/watercolor margin.
Writes 1,000-image zstd Parquet shards in unified Stage 2 schema.
"""
import argparse
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageOps
ImageFile.LOAD_TRUNCATED_IMAGES = True
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

MEDIA_POS_PROMPTS = [
    "a colorful vintage storybook illustration painted in watercolor or gouache",
    "a colored natural history watercolor plate of birds, animals, or plants",
    "a richly colored painted book illustration of a scene or cottage",
    "a watercolor or gouache painting on paper",
    "an oil or tempera painting of a scene",
]
MEDIA_NEG_PROMPTS = [
    "a black and white woodcut engraving or line etching",
    "a monochrome sepia print or pen and ink crosshatching",
    "a printed text page, book cover border, or title page ornament",
    "a geographic map, chart, or technical diagram",
    "a black and white photograph",
    "flat modern digital vector clipart",
]


def is_rich_color_illustration(pil_img, min_mean_sat=0.14, min_vivid_frac=0.16):
    sm = pil_img.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV")
    arr = np.asarray(sm, dtype=np.float32) / 255.0
    s = arr[..., 1]
    v = arr[..., 2]
    # Reject mostly blank white pages with tiny ornaments
    ink_frac = float((v < 0.88).mean())
    if ink_frac < 0.20:
        return False
    return (float(s.mean()) >= min_mean_sat) and (float((s > 0.25).mean()) >= min_vivid_frac)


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
        draw.text((c * tile + 4, r * (tile + 20) + 3), f"{it['source'][:6]} {it['media_margin']:+.3f}", fill=(20, 20, 20))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-keep", type=int, default=8000)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--min-media-margin", type=float, default=0.040)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Already COMPLETE: {out_dir}", flush=True)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    model_dtype = torch.float32 if (device == "cpu" or is_volta) else torch.float16
    print(f"Stage 2A-3 Vintage Illustrations Indexer on {device} dtype={model_dtype}", flush=True)

    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
    media_feats = precompute_media_text_feats(sig_proc, sig_model, device)

    t0 = time.perf_counter()
    stats = Counter()
    source_counts = Counter()
    shard_buf = []
    shard_idx = 0
    total_kept = 0
    preview_samples = []
    buf_imgs, buf_meta = [], []

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"illus_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"illus_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"Wrote {p_fin.name} ({len(shard_buf)} rows, sources={dict(source_counts)})", flush=True)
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
                stats[f"{meta['source']}_drop_margin"] += 1
                continue
            sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            sq.save(bio, format="PNG", optimize=False)
            row = {
                "id": meta["id"],
                "source": meta["source"],
                "title": meta["title"],
                "artist": meta["artist"],
                "medium": meta["medium"],
                "genre": meta["genre"],
                "style": meta["style"],
                "media_margin": round(float(m), 4),
                "image_png": bio.getvalue(),
            }
            shard_buf.append(row)
            total_kept += 1
            source_counts[meta["source"]] += 1
            stats[f"{meta['source']}_kept"] += 1
            if len(preview_samples) < 24:
                preview_samples.append(row)
            if len(shard_buf) >= args.shard_size:
                write_shard()
        buf_imgs.clear()
        buf_meta.clear()

    # --- 1. gigant/oldbookillustrations ---
    print("=== [1/2] Streaming gigant/oldbookillustrations ===", flush=True)
    try:
        ds_obi = load_dataset("gigant/oldbookillustrations", split="train", streaming=True)
        for idx, r in enumerate(ds_obi):
            if total_kept >= args.max_keep:
                break
            stats["obi_scanned"] += 1
            img = r.get("1600px") or r.get("rawscan")
            if img is None:
                continue
            img = img.convert("RGB")
            w, h = img.size
            if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
                continue
            if not is_rich_color_illustration(img, min_mean_sat=0.12, min_vivid_frac=0.12):
                stats["obi_drop_bw"] += 1
                continue
            title_parts = [str(r.get("illustration_subject") or ""), str(r.get("book_title") or ""), str(r.get("info_alt") or "")]
            title = " — ".join(p.strip() for p in title_parts if p.strip())[:180]
            buf_imgs.append(img)
            buf_meta.append({
                "id": f"obi_{idx:05d}",
                "source": "oldbookillustrations",
                "title": title,
                "artist": str(r.get("artist_name") or "")[:100],
                "medium": "vintage book illustration",
                "genre": "illustration",
                "style": str(r.get("date_published") or "vintage")[:40],
            })
            if len(buf_imgs) >= args.batch_size:
                flush_batch()
        flush_batch()
    except Exception as e:
        print(f"oldbookillustrations error (continuing): {e}", flush=True)

    # --- 2. biglam/british-library-book-images (plates + medium configs) ---
    for cfg_name in ("plates", "medium"):
        print(f"=== [2/2] Streaming biglam/british-library-book-images ({cfg_name}) ===", flush=True)
        try:
            ds_bl = load_dataset("biglam/british-library-book-images", cfg_name, split="train", streaming=True)
            for idx, r in enumerate(ds_bl):
                if total_kept >= args.max_keep:
                    break
                stats[f"bl_{cfg_name}_scanned"] += 1
                img = r.get("image")
                if img is None:
                    continue
                img = img.convert("RGB")
                w, h = img.size
                if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
                    continue
                if not is_rich_color_illustration(img, min_mean_sat=0.14, min_vivid_frac=0.16):
                    stats[f"bl_{cfg_name}_drop_bw"] += 1
                    continue
                buf_imgs.append(img)
                buf_meta.append({
                    "id": f"bl_{cfg_name[:2]}_{idx:06d}",
                    "source": "british_library",
                    "title": str(r.get("image_type") or "vintage book illustration")[:120],
                    "artist": "",
                    "medium": "19th-century color book illustration",
                    "genre": "illustration",
                    "style": str(r.get("date") or "19th-century")[:40],
                })
                if len(buf_imgs) >= args.batch_size:
                    flush_batch()
                    if stats[f"bl_{cfg_name}_scanned"] % 5000 == 0:
                        print(f"BL-{cfg_name} scanned={stats[f'bl_{cfg_name}_scanned']} kept={source_counts['british_library']}", flush=True)
            flush_batch()
        except Exception as e:
            print(f"british-library ({cfg_name}) error (continuing): {e}", flush=True)

    write_shard()
    save_preview_grid(preview_samples, out_dir / "preview_illus24.png")

    summary = {
        "source": "illustrations",
        "total_kept": total_kept,
        "source_counts": dict(source_counts),
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("ILLUSTRATIONS COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
