"""
Stage 2A-2: Open-Access Museum CC0 Real-Artwork Indexer.
Sources (all CC0 / Public Domain real artworks with real titles & medium tags):
  1. Cleveland Museum of Art (`links-ads/cma-dataset` on HF, 92k works -> filtered to Paintings/Drawings/Watercolors)
  2. National Gallery of Art (`NationalGalleryOfArt/opendata` CSV + IIIF -> Paintings/Drawings/Watercolors)
  3. Met / Smithsonian / AIC / CMA (`Mitsua/art-museums-pd-440k` on HF -> filtered by color + SigLIP 2 painterly margin)
Writes 1,000-image zstd Parquet shards in unified Stage 2 schema.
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
    "a painted portrait, landscape, or still life artwork",
]
MEDIA_NEG_PROMPTS = [
    "a black and white photograph",
    "a color photograph of an object, vase, coin, or sculpture",
    "a marble or bronze sculpture",
    "a black and white etching or woodcut engraving print",
    "ceramic pottery, textiles, armor, or decorative furniture",
    "a technical diagram, map, or text page",
    "a monochrome lithograph or stippled print",
    "flat digital vector clipart",
]

PAINT_TYPE_KEYWORDS = ("painting", "watercolor", "gouache", "pastel", "drawing", "tempera", "miniature", "fresco", "oil")
REJECT_TYPE_KEYWORDS = (
    "photograph", "sculpture", "ceramic", "textile", "armor", "coin", "furniture",
    "jewelry", "glass", "metalwork", "engraving", "etching", "woodcut", "lithograph",
    "intaglio", "relief", "vessel", "pottery", "print", "silver", "bronze", "jade",
)


def is_colorful_enough(pil_img, min_mean_sat=0.10, min_vivid_frac=0.10):
    sm = pil_img.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV")
    s = np.asarray(sm, dtype=np.float32)[..., 1] / 255.0
    return (float(s.mean()) >= min_mean_sat) and (float((s > 0.22).mean()) >= min_vivid_frac)


def meta_looks_painterly(text):
    lo = (text or "").lower()
    if not lo:
        return True
    if any(k in lo for k in REJECT_TYPE_KEYWORDS):
        # Allow if explicitly watercolor/gouache/painting even if 'print' appears in notes
        if not any(k in lo for k in ("oil on", "watercolor", "gouache", "tempera", "painting")):
            return False
    return any(k in lo for k in PAINT_TYPE_KEYWORDS)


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


def fetch_url_pil(url, timeout=12):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PaintGPT-Research/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None


def iter_nga_records(cache_dir, max_candidates=18000):
    """Download NGA CC0 objects.csv + published_images.csv and yield (url, meta) for painted/drawn works."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    obj_csv = cache_dir / "nga_objects.csv"
    img_csv = cache_dir / "nga_published_images.csv"
    if not obj_csv.exists():
        print("Downloading NGA objects.csv...", flush=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects.csv", obj_csv
        )
    if not img_csv.exists():
        print("Downloading NGA published_images.csv...", flush=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/published_images.csv", img_csv
        )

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

    print(f"NGA metadata matched {len(wanted_objs)} painted/watercolor objects", flush=True)
    seen = set()
    cands = []
    with open(img_csv, newline="", encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            oid = row.get("depictstmsobjectid")
            if oid not in wanted_objs or oid in seen:
                continue
            iiif = (row.get("iiifurl") or "").strip()
            if not iiif:
                continue
            if row.get("viewtype") not in ("primary", ""):
                continue
            seen.add(oid)
            m = dict(wanted_objs[oid])
            m["id"] = f"nga_{oid}"
            m["source"] = "nga"
            cands.append((f"{iiif}/full/!512,512/0/default.jpg", m))
            if len(cands) >= max_candidates:
                break
    print(f"NGA IIIF candidates ready: {len(cands)}", flush=True)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--max-cma", type=int, default=8000)
    ap.add_argument("--max-nga", type=int, default=10000)
    ap.add_argument("--max-mitsua", type=int, default=6000)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--min-media-margin", type=float, default=0.045)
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
    print(f"Stage 2A-2 Museum CC0 Indexer on {device} dtype={model_dtype}", flush=True)

    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
    media_feats = precompute_media_text_feats(sig_proc, sig_model, device)

    t0 = time.perf_counter()
    stats = Counter()
    source_counts = Counter()
    shard_buf = []
    shard_idx = 0
    preview_samples = []
    buf_imgs, buf_meta = [], []

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"museums_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"museums_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"Wrote {p_fin.name} ({len(shard_buf)} rows, sources={dict(source_counts)})", flush=True)
        shard_idx += 1
        shard_buf.clear()

    def flush_batch(cap_by_src):
        if not buf_imgs:
            return
        margins = score_batch(sig_proc, sig_model, model_dtype, device, media_feats, buf_imgs)
        for im, meta, m in zip(buf_imgs, buf_meta, margins):
            src = meta["source"]
            if source_counts[src] >= cap_by_src[src]:
                continue
            if m < args.min_media_margin:
                stats[f"{src}_drop_margin"] += 1
                continue
            sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            sq.save(bio, format="PNG", optimize=False)
            row = {
                "id": meta["id"],
                "source": src,
                "title": meta["title"],
                "artist": meta["artist"],
                "medium": meta["medium"],
                "genre": meta["genre"],
                "style": meta["style"],
                "media_margin": round(float(m), 4),
                "image_png": bio.getvalue(),
            }
            shard_buf.append(row)
            source_counts[src] += 1
            stats[f"{src}_kept"] += 1
            if len(preview_samples) < 24 and (source_counts[src] % 50 == 1):
                preview_samples.append(row)
            if len(shard_buf) >= args.shard_size:
                write_shard()
        buf_imgs.clear()
        buf_meta.clear()

    caps = {"cma": args.max_cma, "nga": args.max_nga, "mitsua": args.max_mitsua}

    # --- 1. Cleveland Museum of Art (links-ads/cma-dataset) ---
    print("=== [1/3] Streaming links-ads/cma-dataset ===", flush=True)
    try:
        ds_cma = load_dataset("links-ads/cma-dataset", split="train", streaming=True)
        for idx, r in enumerate(ds_cma):
            if source_counts["cma"] >= args.max_cma:
                break
            stats["cma_scanned"] += 1
            md = r.get("metadata") or {}
            if isinstance(md, str):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            typ = str(md.get("type") or md.get("department") or "")
            tech = str(md.get("technique") or "")
            if not meta_looks_painterly(f"{typ} {tech}"):
                stats["cma_drop_meta"] += 1
                continue
            img = r.get("image")
            if img is None:
                continue
            img = img.convert("RGB")
            w, h = img.size
            if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
                continue
            if not is_colorful_enough(img):
                stats["cma_drop_bw"] += 1
                continue
            creators = md.get("creators") or []
            artist = ""
            if isinstance(creators, list) and creators and isinstance(creators[0], dict):
                artist = str(creators[0].get("description") or "")[:100]
            buf_imgs.append(img)
            buf_meta.append({
                "id": f"cma_{r.get('id', idx)}",
                "source": "cma",
                "title": str(md.get("title") or "")[:180],
                "artist": artist,
                "medium": (tech or typ)[:120],
                "genre": (typ or "painting").lower()[:40],
                "style": str(md.get("culture") or "")[:40],
            })
            if len(buf_imgs) >= args.batch_size:
                flush_batch(caps)
                if stats["cma_scanned"] % 5000 == 0:
                    print(f"CMA scanned={stats['cma_scanned']} kept={source_counts['cma']}", flush=True)
        flush_batch(caps)
    except Exception as e:
        print(f"CMA stream error (continuing): {e}", flush=True)

    # --- 2. National Gallery of Art (CC0 CSV + IIIF) ---
    print("=== [2/3] Fetching National Gallery of Art CC0 IIIF ===", flush=True)
    try:
        nga_cands = iter_nga_records(args.cache_dir, max_candidates=int(args.max_nga * 1.6))
        with ThreadPoolExecutor(max_workers=16) as pool:
            for b0 in range(0, len(nga_cands), 64):
                if source_counts["nga"] >= args.max_nga:
                    break
                chunk = nga_cands[b0 : b0 + 64]
                imgs = list(pool.map(lambda x: fetch_url_pil(x[0]), chunk))
                for img, (_, meta) in zip(imgs, chunk):
                    stats["nga_scanned"] += 1
                    if img is None:
                        stats["nga_dl_fail"] += 1
                        continue
                    w, h = img.size
                    if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
                        continue
                    if not is_colorful_enough(img):
                        stats["nga_drop_bw"] += 1
                        continue
                    buf_imgs.append(img)
                    buf_meta.append(meta)
                    if len(buf_imgs) >= args.batch_size:
                        flush_batch(caps)
                if stats["nga_scanned"] % 1024 == 0:
                    print(f"NGA scanned={stats['nga_scanned']} kept={source_counts['nga']} fail={stats['nga_dl_fail']}", flush=True)
        flush_batch(caps)
    except Exception as e:
        print(f"NGA error (continuing): {e}", flush=True)

    # --- 3. Mitsua/art-museums-pd-440k (Met + Smithsonian + AIC + CMA) ---
    print("=== [3/3] Streaming Mitsua/art-museums-pd-440k ===", flush=True)
    try:
        ds_m = load_dataset("Mitsua/art-museums-pd-440k", split="train", streaming=True)
        for idx, r in enumerate(ds_m):
            if source_counts["mitsua"] >= args.max_mitsua:
                break
            stats["mitsua_scanned"] += 1
            md = r.get("json") or {}
            if isinstance(md, (bytes, str)):
                try:
                    md = json.loads(md)
                except Exception:
                    md = {}
            meta_str = " ".join(str(md.get(k) or "") for k in ("classification", "medium", "objectName", "type", "technique", "department"))
            if meta_str.strip() and not meta_looks_painterly(meta_str):
                stats["mitsua_drop_meta"] += 1
                continue
            img = r.get("jpg") or r.get("image")
            if img is None:
                continue
            img = img.convert("RGB")
            w, h = img.size
            if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
                continue
            if not is_colorful_enough(img):
                stats["mitsua_drop_bw"] += 1
                continue
            key = str(r.get("__key__") or idx)
            buf_imgs.append(img)
            buf_meta.append({
                "id": f"mit_{key[:24]}_{idx}",
                "source": "mitsua",
                "title": str(md.get("title") or md.get("caption") or "")[:180],
                "artist": str(md.get("artist") or md.get("artistDisplayName") or "")[:100],
                "medium": str(md.get("medium") or md.get("technique") or md.get("classification") or "painting")[:120],
                "genre": str(md.get("classification") or "painting").lower()[:40],
                "style": str(md.get("source") or md.get("museum") or "museum")[:40],
            })
            if len(buf_imgs) >= args.batch_size:
                flush_batch(caps)
                if stats["mitsua_scanned"] % 3000 == 0:
                    print(f"Mitsua scanned={stats['mitsua_scanned']} kept={source_counts['mitsua']}", flush=True)
        flush_batch(caps)
    except Exception as e:
        print(f"Mitsua stream error (continuing): {e}", flush=True)

    write_shard()
    save_preview_grid(preview_samples, out_dir / "preview_museums24.png")

    summary = {
        "source": "museums_cc0",
        "total_kept": sum(source_counts.values()),
        "source_counts": dict(source_counts),
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("MUSEUMS COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
