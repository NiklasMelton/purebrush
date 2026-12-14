"""
Stage 3A: Modular Real-Artwork Indexer targeting ~160k+ NEW real artworks (toward ~200k total).
Supported sources (--source):
  - openbrush    : Trever896/openbrush-75k (75k public-domain paintings + rich metadata)
  - wikiart_full : Artificio/WikiArt (103k WikiArt w/ title & description, dHash-deduped vs Stage 1+2)
  - emoart       : printblue/EmoArt-130k (132k artworks across 56 painting styles)
  - weart        : ZexiJia/WeART (138k artworks)
  - museums_ext  : metmuseum/openaccess (paintings/drawings/watercolors) + swiss-ai/smithsonian + chcaa/northern-landscape-painting
All sources: HSV color check (drops B&W woodcuts/photos), SigLIP 2 painterly margin, O(1) 64-bit dHash dedup,
and milldash-compatible progress logging.
"""
import argparse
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
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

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
    "a color photograph of real life, a building, or a museum object",
    "a marble or bronze sculpture",
    "a black and white etching or woodcut engraving print",
    "ceramic pottery, textiles, armor, coins, or decorative furniture",
    "a technical diagram, map, or text page",
    "flat digital vector clipart or UI icon",
    "an abstract geometric pattern with no recognizable subject",
]

PAINT_WORDS = ("painting", "watercolor", "gouache", "pastel", "drawing", "tempera", "miniature", "fresco", "oil", "acrylic", "chalk")
REJECT_WORDS = ("photograph", "sculpture", "ceramic", "textile", "armor", "coin", "furniture", "jewelry", "glass", "metalwork", "engraving", "etching", "woodcut", "lithograph", "vessel", "pottery", "silver", "bronze", "jade")


def compute_dhash64(pil_img):
    g = pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(int(b))
    return int(val)


def is_colorful_enough(pil_img, min_mean_sat=0.09, min_vivid_frac=0.08):
    sm = pil_img.resize((64, 64), Image.Resampling.BILINEAR).convert("HSV")
    s = np.asarray(sm, dtype=np.float32)[..., 1] / 255.0
    return (float(s.mean()) >= min_mean_sat) and (float((s > 0.22).mean()) >= min_vivid_frac)


def meta_looks_painterly(text):
    lo = (text or "").lower()
    if not lo:
        return True
    if any(k in lo for k in REJECT_WORDS):
        if not any(k in lo for k in ("oil on", "watercolor", "gouache", "tempera", "painting")):
            return False
    return any(k in lo for k in PAINT_WORDS)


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


def fetch_url_pil(url, timeout=12):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PaintGPT-Research/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["openbrush", "wikiart_full", "emoart", "weart", "met", "smithsonian", "northern_landscape", "museums_ext"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--existing-dhash", default="")
    ap.add_argument("--max-keep", type=int, default=45000)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--min-media-margin", type=float, default=0.035)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Already COMPLETE: {out_dir}", flush=True)
        return

    seen_hashes = set()
    if args.existing_dhash and Path(args.existing_dhash).exists():
        seen_hashes.update(int(x) for x in np.load(args.existing_dhash).tolist())
    print(f"Stage 3A [{args.source}] loaded {len(seen_hashes)} existing dHashes", flush=True)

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
    total_kept = 0
    buf_imgs, buf_meta = [], []

    def write_shard():
        nonlocal shard_idx
        if not shard_buf:
            return
        p_tmp = out_dir / f"{args.source}_{shard_idx:03d}.parquet.tmp"
        p_fin = out_dir / f"{args.source}_{shard_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(shard_buf), p_tmp, compression="zstd")
        p_tmp.rename(p_fin)
        print(f"shard {shard_idx+1} | sample {total_kept}/{args.max_keep} | wrote {p_fin.name} ({len(shard_buf)} rows)", flush=True)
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
                stats["drop_margin"] += 1
                continue
            sq = ImageOps.fit(im, (400, 400), method=Image.Resampling.LANCZOS)
            bio = io.BytesIO()
            sq.save(bio, format="PNG", optimize=False)
            shard_buf.append({
                "id": meta["id"],
                "source": meta["source"],
                "title": meta["title"],
                "artist": meta["artist"],
                "medium": meta["medium"],
                "genre": meta["genre"],
                "style": meta["style"],
                "media_margin": round(float(m), 4),
                "dhash64": f"{meta['dhash64']:016x}",
                "image_png": bio.getvalue(),
            })
            total_kept += 1
            stats["kept"] += 1
            if len(shard_buf) >= args.shard_size:
                write_shard()
        buf_imgs.clear()
        buf_meta.clear()

    def consider(img, meta):
        stats["scanned"] += 1
        if img is None:
            return
        try:
            img = img.convert("RGB")
        except Exception:
            return
        w, h = img.size
        if min(w, h) < 256 or max(w, h) / max(1, min(w, h)) > 1.85:
            stats["drop_geom"] += 1
            return
        if not is_colorful_enough(img):
            stats["drop_bw"] += 1
            return
        dh = compute_dhash64(img)
        if dh in seen_hashes:
            stats["drop_dup"] += 1
            return
        seen_hashes.add(dh)
        meta["dhash64"] = dh
        buf_imgs.append(img)
        buf_meta.append(meta)
        if len(buf_imgs) >= args.batch_size:
            flush_batch()
            if stats["scanned"] % 5000 == 0:
                dt = time.perf_counter() - t0
                print(f"sample {total_kept}/{args.max_keep} | scanned={stats['scanned']} dup={stats['drop_dup']} drop_m={stats['drop_margin']} ({dt:.0f}s)", flush=True)

    try:
        if args.source == "openbrush":
            ds = load_dataset("Trever896/openbrush-75k", split="train", streaming=True)
            for idx, r in enumerate(ds):
                if total_kept >= args.max_keep:
                    break
                genre = str(r.get("genre") or "")
                if "abstract" in genre.lower():
                    stats["drop_abstract"] += 1
                    continue
                consider(r.get("image"), {
                    "id": f"ob_{r.get('id', idx)}",
                    "source": "openbrush",
                    "title": str(r.get("subject") or "")[:180],
                    "artist": str(r.get("artist") or "")[:100],
                    "medium": str(r.get("style_description") or r.get("style") or "painting")[:120],
                    "genre": genre[:40] or "painting",
                    "style": str(r.get("style") or "")[:40],
                })
        elif args.source == "wikiart_full":
            ds = load_dataset("Artificio/WikiArt", split="train", streaming=True)
            for idx, r in enumerate(ds):
                if total_kept >= args.max_keep:
                    break
                genre = str(r.get("genre") or "")
                if "abstract" in genre.lower():
                    stats["drop_abstract"] += 1
                    continue
                consider(r.get("image"), {
                    "id": f"waf_{idx:06d}",
                    "source": "wikiart_full",
                    "title": str(r.get("title") or "")[:180],
                    "artist": str(r.get("artist") or "")[:100],
                    "medium": f"{r.get('style','')} {genre}".strip()[:120],
                    "genre": genre[:40] or "painting",
                    "style": str(r.get("style") or "")[:40],
                })
        elif args.source == "emoart":
            ds = load_dataset("printblue/EmoArt-130k", split="train", streaming=True)
            for idx, r in enumerate(ds):
                if total_kept >= args.max_keep:
                    break
                key = str(r.get("__key__") or idx)
                consider(r.get("jpg") or r.get("image"), {
                    "id": f"emo_{idx:06d}",
                    "source": "emoart",
                    "title": "",
                    "artist": "",
                    "medium": "painting",
                    "genre": "painting",
                    "style": key.split("/")[0][:40] if "/" in key else "art",
                })
        elif args.source == "weart":
            ds = load_dataset("ZexiJia/WeART", split="train", streaming=True)
            for idx, r in enumerate(ds):
                if total_kept >= args.max_keep:
                    break
                consider(r.get("jpg") or r.get("image"), {
                    "id": f"wea_{idx:06d}",
                    "source": "weart",
                    "title": "",
                    "artist": "",
                    "medium": "painting",
                    "genre": "painting",
                    "style": "art",
                })
        elif args.source in ("museums_ext", "northern_landscape", "smithsonian", "met"):
            if args.source in ("museums_ext", "northern_landscape"):
                print("=== chcaa/northern-landscape-painting ===", flush=True)
                try:
                    ds_nl = load_dataset("chcaa/northern-landscape-painting", split="train", streaming=True)
                    for idx, r in enumerate(ds_nl):
                        if total_kept >= args.max_keep:
                            break
                        consider(r.get("image"), {
                            "id": f"nl_{idx:05d}",
                            "source": "northern_landscape",
                            "title": str(r.get("title") or "")[:180],
                            "artist": str(r.get("artist") or "")[:100],
                            "medium": "landscape painting",
                            "genre": "landscape",
                            "style": str(r.get("date") or "scandinavian")[:40],
                        })
                    flush_batch()
                except Exception as e:
                    print(f"northern-landscape error: {e}", flush=True)

            if args.source in ("museums_ext", "smithsonian"):
                print("=== swiss-ai/smithsonian ===", flush=True)
                try:
                    ds_sm = load_dataset("swiss-ai/smithsonian", split="train", streaming=True)
                    for idx, r in enumerate(ds_sm):
                        if total_kept >= args.max_keep:
                            break
                        meta_s = f"{r.get('collection','')} {r.get('data_source','')} {r.get('title','')}"
                        if not meta_looks_painterly(meta_s) and "art" not in meta_s.lower() and "portrait" not in meta_s.lower():
                            stats["drop_meta"] += 1
                            continue
                        consider(r.get("image"), {
                            "id": f"sm_{idx:06d}",
                            "source": "smithsonian",
                            "title": str(r.get("title") or "")[:180],
                            "artist": "",
                            "medium": str(r.get("collection") or "painting")[:120],
                            "genre": "painting",
                            "style": str(r.get("data_source") or "smithsonian")[:40],
                        })
                    flush_batch()
                except Exception as e:
                    print(f"smithsonian error: {e}", flush=True)

            if args.source in ("museums_ext", "met"):
                print("=== metmuseum/openaccess ===", flush=True)
                try:
                    ds_met = load_dataset("metmuseum/openaccess", split="train", streaming=True)
                    url_batch = []
                    with ThreadPoolExecutor(max_workers=16) as pool:
                        for idx, r in enumerate(ds_met):
                            if total_kept >= args.max_keep:
                                break
                            if not r.get("isPublicDomain"):
                                continue
                            dept = str(r.get("department") or "")
                            objn = str(r.get("objectName") or "")
                            if not meta_looks_painterly(f"{dept} {objn}"):
                                stats["drop_meta"] += 1
                                continue
                            url = str(r.get("primaryImageSmall") or r.get("primaryImage") or "").strip()
                            if not url.startswith("http"):
                                continue
                            url_batch.append((url, {
                                "id": f"met_{r.get('objectID', idx)}",
                                "source": "met",
                                "title": str(r.get("title") or "")[:180],
                                "artist": "",
                                "medium": f"{dept} {objn}".strip()[:120],
                                "genre": (objn or "painting").lower()[:40],
                                "style": str(r.get("culture") or r.get("period") or "met")[:40],
                            }))
                            if len(url_batch) >= 64:
                                imgs = list(pool.map(lambda x: fetch_url_pil(x[0]), url_batch))
                                for im, m in zip(imgs, [x[1] for x in url_batch]):
                                    if total_kept >= args.max_keep:
                                        break
                                    consider(im, m)
                                url_batch.clear()
                        if url_batch and total_kept < args.max_keep:
                            imgs = list(pool.map(lambda x: fetch_url_pil(x[0]), url_batch))
                            for im, m in zip(imgs, [x[1] for x in url_batch]):
                                if total_kept >= args.max_keep:
                                    break
                                consider(im, m)
                    flush_batch()
                except Exception as e:
                    print(f"met error: {e}", flush=True)
    except Exception as e:
        print(f"Stream ended with error (saving collected shards): {e}", flush=True)

    flush_batch()
    write_shard()

    summary = {
        "source": args.source,
        "total_kept": total_kept,
        "num_shards": shard_idx,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "stats": dict(stats),
    }
    (out_dir / "index_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print(f"STAGE3 INDEX [{args.source}] COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
