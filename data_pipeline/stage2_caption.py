"""
Stage 2C: Sharded VLM Captioning of ORIGINAL real artworks (enriched with real museum/book titles & medium tags)
+ SigLIP 2 text-image alignment scoring against RENDERED drawing.js PNGs.
No safe_for_village filtering. Concise back-to-front detailed captions (35-48 words) so all depth planes fit inside
SigLIP 2's 64-token text context window.
"""
import argparse
import gc
import io
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration

SYSTEM_PROMPT = (
    "You are an art dataset curator writing training captions for a painting generator. "
    "Return ONLY valid JSON with no markdown fences and no extra text."
)


def build_user_prompt(r):
    meta_bits = []
    title = (r.get("title") or "").strip()
    medium = (r.get("medium") or "").strip()
    genre = (r.get("genre") or "").replace("_", " ").strip()
    style = (r.get("style") or "").replace("_", " ").strip()
    if title:
        meta_bits.append(f"title='{title[:120]}'")
    if medium:
        meta_bits.append(f"medium={medium[:80]}")
    if genre and genre.lower() != "unknown genre":
        meta_bits.append(f"genre={genre}")
    if style:
        meta_bits.append(f"style={style}")
    meta_line = f"Metadata context: {', '.join(meta_bits)}.\n" if meta_bits else ""
    return (
        f"{meta_line}"
        "Look closely at this original artwork and return a single JSON object with exactly 3 keys:\n"
        '- "short": 8-15 word natural painting prompt naming the main concrete subjects and setting (NO artist names).\n'
        '- "medium": 1-2 concise sentences (20-35 words) describing subjects, color palette, lighting, and medium/brush style (NO artist names).\n'
        '- "detailed": 35-48 words total describing concrete objects and colors strictly back-to-front: "Background: ... Midground: ... Foreground: ...".'
    )


def parse_caption_json(raw_text, r):
    text = raw_text.strip()
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
        if m:
            text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
        short = str(obj.get("short") or "").strip()
        medium = str(obj.get("medium") or "").strip()
        detailed = str(obj.get("detailed") or "").strip()
        if short and medium:
            return short, medium, detailed or medium, True
    except Exception:
        pass
    title = (r.get("title") or "").strip()
    med = (r.get("medium") or r.get("genre") or "painting").replace("_", " ").strip()
    fallback = f"{title}, {med}" if title else f"a {med} artwork"
    return fallback, fallback, fallback, False


@torch.inference_mode()
def caption_batch(processor, model, device, batch_rows):
    texts, imgs = [], []
    for r in batch_rows:
        imgs.append(Image.open(io.BytesIO(r["orig_image_png"])).convert("RGB"))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": build_user_prompt(r)},
                ],
            },
        ]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(device)
    in_len = inputs["input_ids"].shape[1]
    gen_ids = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    out_texts = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
    return [parse_caption_json(raw, r) for r, raw in zip(batch_rows, out_texts)]


@torch.inference_mode()
def score_siglip_alignment(records, device):
    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=torch.float32, local_files_only=True).to(device).eval()

    bs = 64
    cos_short_all, cos_med_all = [], []
    for i in range(0, len(records), bs):
        chunk = records[i : i + bs]
        imgs = [Image.open(io.BytesIO(r["rendered_png"])).convert("RGB") for r in chunk]
        s_txts = [r["caption_short"] for r in chunk]
        m_txts = [r["caption_medium"] for r in chunk]

        im_in = sig_proc(images=imgs, return_tensors="pt").to(device)
        im_f = sig_model.get_image_features(pixel_values=im_in["pixel_values"].float())
        if not torch.is_tensor(im_f):
            im_f = im_f.pooler_output
        im_f = im_f.float()
        im_f = im_f / im_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        for txts, out_list in ((s_txts, cos_short_all), (m_txts, cos_med_all)):
            t_in = sig_proc(text=txts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            t_f = sig_model.get_text_features(input_ids=t_in["input_ids"])
            if not torch.is_tensor(t_f):
                t_f = t_f.pooler_output
            t_f = t_f.float()
            t_f = t_f / t_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            sims = (im_f * t_f).sum(dim=-1).cpu().numpy()
            out_list.extend([round(float(x), 4) for x in sims])

    for r, cs, cm in zip(records, cos_short_all, cos_med_all):
        r["siglip_render_short_cos"] = cs
        r["siglip_render_medium_cos"] = cm
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-parquet", required=True)
    ap.add_argument("--rendered-parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--checkpoint-every", type=int, default=32)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "COMPLETE").exists():
        print(f"Caption shard already COMPLETE: {out_dir}", flush=True)
        return

    in_tbl = pq.read_table(args.input_parquet, columns=["id", "image_png"])
    orig_by_id = dict(zip(in_tbl["id"].to_pylist(), in_tbl["image_png"].to_pylist()))

    ren_rows = pq.read_table(args.rendered_parquet).to_pylist()
    passed_rows = [r for r in ren_rows if r.get("passed_gate") and r["id"] in orig_by_id]

    done_ids = set()
    for pp in sorted(parts_dir.glob("part_*.parquet")):
        try:
            done_ids.update(pq.read_table(pp, columns=["id"])["id"].to_pylist())
        except Exception:
            pp.unlink(missing_ok=True)
    next_part = len(list(parts_dir.glob("part_*.parquet")))

    todo = []
    for r in passed_rows:
        if r["id"] not in done_ids:
            rc = dict(r)
            rc["orig_image_png"] = orig_by_id[r["id"]]
            todo.append(rc)

    print(f"Stage2 Caption {out_dir.name}: passed={len(passed_rows)} done={len(done_ids)} remaining={len(todo)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    vlm_dtype = torch.float16 if is_volta else torch.bfloat16
    bs = args.batch_size if is_volta else max(args.batch_size, 16)

    if todo:
        vlm_ckpt = "Qwen/Qwen2.5-VL-7B-Instruct"
        processor = AutoProcessor.from_pretrained(vlm_ckpt, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_ckpt, torch_dtype=vlm_dtype, local_files_only=True
        ).to(device).eval()

        buf = []
        t0 = time.perf_counter()
        for i in range(0, len(todo), bs):
            batch = todo[i : i + bs]
            results = caption_batch(processor, model, device, batch)
            for r, (c_short, c_med, c_det, ok_json) in zip(batch, results):
                row_out = {k: v for k, v in r.items() if k != "orig_image_png"}
                row_out["caption_short"] = c_short
                row_out["caption_medium"] = c_med
                row_out["caption_detailed"] = c_det
                row_out["caption_json_ok"] = bool(ok_json)
                buf.append(row_out)

            if len(buf) >= args.checkpoint_every:
                ptmp = parts_dir / f"part_{next_part:04d}.parquet.tmp"
                pfin = parts_dir / f"part_{next_part:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(buf), ptmp, compression="zstd")
                ptmp.rename(pfin)
                next_part += 1
                dt = time.perf_counter() - t0
                rate = (i + len(batch)) / max(1e-6, dt)
                print(f"[{out_dir.name}] sample {len(done_ids)+i+len(batch)}/{len(passed_rows)} ({rate:.1f} img/s) ex='{buf[-1]['caption_short'][:60]}'", flush=True)
                buf.clear()

        if buf:
            ptmp = parts_dir / f"part_{next_part:04d}.parquet.tmp"
            pfin = parts_dir / f"part_{next_part:04d}.parquet"
            pq.write_table(pa.Table.from_pylist(buf), ptmp, compression="zstd")
            ptmp.rename(pfin)
            buf.clear()

        del model, processor
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    all_parts = sorted(parts_dir.glob("part_*.parquet"))
    merged_rows = pa.concat_tables([pq.read_table(pp) for pp in all_parts]).to_pylist()
    merged_rows = score_siglip_alignment(merged_rows, device)

    out_pq_tmp = out_dir / f"{out_dir.name}_captioned.parquet.tmp"
    out_pq = out_dir / f"{out_dir.name}_captioned.parquet"
    pq.write_table(pa.Table.from_pylist(merged_rows), out_pq_tmp, compression="zstd")
    out_pq_tmp.rename(out_pq)

    json_ok_n = sum(1 for r in merged_rows if r["caption_json_ok"])
    summary = {
        "shard": out_dir.name,
        "count_total": len(merged_rows),
        "json_ok_rate": round(json_ok_n / max(1, len(merged_rows)), 4),
        "median_render_short_cos": round(float(np.median([r["siglip_render_short_cos"] for r in merged_rows])), 4),
        "median_render_medium_cos": round(float(np.median([r["siglip_render_medium_cos"] for r in merged_rows])), 4),
    }
    (out_dir / f"{out_dir.name}_caption_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("STAGE2 CAPTION SHARD COMPLETE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
