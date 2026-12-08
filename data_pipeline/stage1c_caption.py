"""
Stage 1C: Sharded VLM Captioning of ORIGINAL WikiArt paintings (augmented with genre & style metadata)
+ SigLIP 2 text-image alignment scoring against the RENDERED drawing.js PNGs.
Preemption-safe: checkpoints every 32 images to captions/shard_XX/parts/part_XXXX.parquet.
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


def build_user_prompt(genre, style):
    g_clean = genre.replace("_", " ") if genre and genre != "Unknown Genre" else "painting"
    s_clean = style.replace("_", " ") if style else "painterly"
    return (
        f"Metadata context: genre={g_clean}, style={s_clean}.\n"
        "Look closely at this original painting and return a single JSON object with exactly 4 keys:\n"
        '- "short": 8-15 word natural painting prompt describing the main subject and setting (NO artist names).\n'
        '- "medium": 1-2 sentence painterly description covering subject, color palette, lighting, and brush style (NO artist names).\n'
        '- "detailed": 2-3 sentences describing spatial composition strictly back-to-front (Background: ... Midground: ... Foreground: ...).\n'
        '- "safe_for_village": boolean, false ONLY if the painting contains nudity (exposed breasts/genitalia/nude figures) or graphic violence, otherwise true.'
    )


def parse_caption_json(raw_text, genre, style):
    text = raw_text.strip()
    # Strip markdown fences if present
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
        if m:
            text = m.group(1)
    # Extract outermost JSON object
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
        short = str(obj.get("short") or "").strip()
        medium = str(obj.get("medium") or "").strip()
        detailed = str(obj.get("detailed") or "").strip()
        safe = bool(obj.get("safe_for_village", True))
        if short and medium:
            return short, medium, detailed or medium, safe, True
    except Exception:
        pass
    g_clean = genre.replace("_", " ") if genre and genre != "Unknown Genre" else "scene"
    s_clean = style.replace("_", " ") if style else "painterly"
    fallback = f"a {s_clean.lower()} {g_clean.lower()} painting"
    return fallback, fallback, fallback, True, False


@torch.inference_mode()
def caption_batch(processor, model, device, batch_rows):
    texts = []
    imgs = []
    for r in batch_rows:
        im = Image.open(io.BytesIO(r["orig_image_png"])).convert("RGB")
        imgs.append(im)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": build_user_prompt(r["genre"], r["style"])},
                ],
            },
        ]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(device)
    in_len = inputs["input_ids"].shape[1]
    gen_ids = model.generate(
        **inputs,
        max_new_tokens=220,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    out_texts = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
    parsed = []
    for r, raw in zip(batch_rows, out_texts):
        parsed.append(parse_caption_json(raw, r["genre"], r["style"]))
    return parsed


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

    # Join passed rendered rows with their original 400x400 WikiArt PNGs
    in_tbl = pq.read_table(args.input_parquet, columns=["id", "image_png"])
    orig_by_id = dict(zip(in_tbl["id"].to_pylist(), in_tbl["image_png"].to_pylist()))

    ren_rows = pq.read_table(args.rendered_parquet).to_pylist()
    passed_rows = [r for r in ren_rows if r.get("passed_gate") and r["id"] in orig_by_id]

    # Resume support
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
            r_copy = dict(r)
            r_copy["orig_image_png"] = orig_by_id[r["id"]]
            todo.append(r_copy)

    print(f"Shard {out_dir.name}: passed={len(passed_rows)} already_done={len(done_ids)} remaining={len(todo)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    vlm_dtype = torch.float16 if is_volta else torch.bfloat16
    bs = args.batch_size if is_volta else max(args.batch_size, 16)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}) vlm_dtype={vlm_dtype} bs={bs}", flush=True)

    if todo:
        vlm_ckpt = "Qwen/Qwen2.5-VL-7B-Instruct"
        processor = AutoProcessor.from_pretrained(vlm_ckpt, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            vlm_ckpt,
            torch_dtype=vlm_dtype,
            local_files_only=True,
        ).to(device).eval()

        buf = []
        t0 = time.perf_counter()
        for i in range(0, len(todo), bs):
            batch = todo[i : i + bs]
            results = caption_batch(processor, model, device, batch)
            for r, (c_short, c_med, c_det, safe, ok_json) in zip(batch, results):
                row_out = {k: v for k, v in r.items() if k != "orig_image_png"}
                row_out["caption_short"] = c_short
                row_out["caption_medium"] = c_med
                row_out["caption_detailed"] = c_det
                row_out["safe_for_village"] = bool(safe)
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
                print(f"[{out_dir.name}] captioned {len(done_ids) + i + len(batch)}/{len(passed_rows)} ({rate:.1f} img/s) ex='{buf[-1]['caption_short'][:60]}'", flush=True)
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

    # Load all parts and score SigLIP 2 text-render alignment
    all_parts = sorted(parts_dir.glob("part_*.parquet"))
    merged_rows = pa.concat_tables([pq.read_table(pp) for pp in all_parts]).to_pylist()
    merged_rows = score_siglip_alignment(merged_rows, device)

    out_pq_tmp = out_dir / f"{out_dir.name}_captioned.parquet.tmp"
    out_pq = out_dir / f"{out_dir.name}_captioned.parquet"
    pq.write_table(pa.Table.from_pylist(merged_rows), out_pq_tmp, compression="zstd")
    out_pq_tmp.rename(out_pq)

    safe_n = sum(1 for r in merged_rows if r["safe_for_village"])
    json_ok_n = sum(1 for r in merged_rows if r["caption_json_ok"])
    summary = {
        "shard": out_dir.name,
        "count_total": len(merged_rows),
        "count_safe": safe_n,
        "count_unsafe": len(merged_rows) - safe_n,
        "json_ok_rate": round(json_ok_n / max(1, len(merged_rows)), 4),
        "median_render_short_cos": round(float(np.median([r["siglip_render_short_cos"] for r in merged_rows])), 4),
        "median_render_medium_cos": round(float(np.median([r["siglip_render_medium_cos"] for r in merged_rows])), 4),
        "samples": [
            {
                "id": r["id"],
                "genre": r["genre"],
                "style": r["style"],
                "safe": r["safe_for_village"],
                "short": r["caption_short"],
                "medium": r["caption_medium"],
                "cos_med": r["siglip_render_medium_cos"],
            }
            for r in merged_rows[:5]
        ],
    }
    (out_dir / f"{out_dir.name}_caption_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "COMPLETE").touch()
    print("CAPTION SHARD COMPLETE:", json.dumps({k: v for k, v in summary.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()
