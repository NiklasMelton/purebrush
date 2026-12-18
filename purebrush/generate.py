"""
PureBrush — Standalone Text-to-Painting Generator & End-to-End Evaluator.

Architecture (~984M unique inference params):
  - Stage 1: DreamShaper-8 (SD 1.5) + Hyper-SD 8-step LoRA merged UNet (859.5M)
             + CLIP Text Encoder (123.1M) + TAESD Tiny AutoEncoder Decoder (1.2M),
             DDIM trailing scheduler (8 steps @ 512x512, CFG 1.0 single-pass)
  - Stage 2: 0-Parameter Pure-Brushstroke Differentiable Vectorizer (purebrush/diff_vectorizer.py,
             with tile-parallel C++17 CPU acceleration) or optional fast hybrid vectorizer
             (purebrush/plan_vectorizer.py), emitting native renderer/drawing.js (version: 1) JSON.

Runs on Apple Silicon (MPS), CUDA GPU, or CPU.

Examples:
  # Generate a single painting:
  python3 purebrush/generate.py \
    --prompt "A gleaming copper teapot beside two fresh lemons on a linen cloth" \
    --out-json teapot.json --out-plan teapot_plan.png

  # Run full 24-prompt minimal-pair evaluation + latency benchmark:
  python3 purebrush/generate.py \
    --eval-minimal-pairs eval/minimal_pair_prompts.json \
    --svg2drawing renderer/svg2drawing.mjs \
    --out-dir results/e2e_eval
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import AutoencoderTiny, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from purebrush.diff_vectorizer import DiffVectorizerConfig, vectorize_image_diff  # noqa: E402
from purebrush.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def pick_device(req: str):
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _from_pretrained_local_first(cls, *args, **kwargs):
    try:
        return cls.from_pretrained(*args, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(*args, **kwargs)


def load_pipeline(unet_dir: str, base_model: str, device: torch.device, dtype: torch.dtype):
    unet = UNet2DConditionModel.from_pretrained(unet_dir, torch_dtype=dtype)
    tokenizer = _from_pretrained_local_first(CLIPTokenizer, base_model, subfolder="tokenizer")
    try:
        text_encoder = _from_pretrained_local_first(CLIPTextModel, base_model, subfolder="text_encoder", variant="fp16", torch_dtype=dtype)
    except Exception:
        text_encoder = _from_pretrained_local_first(CLIPTextModel, base_model, subfolder="text_encoder", torch_dtype=dtype)
    vae = _from_pretrained_local_first(AutoencoderTiny, "madebyollin/taesd", torch_dtype=dtype)
    scheduler = _from_pretrained_local_first(DDIMScheduler, base_model, subfolder="scheduler", timestep_spacing="trailing")
    pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    return pipe


def generate_one(pipe, prompt: str, device: torch.device, res=512, steps=8, cfg=1.0, strokes=900, seed=2026, vectorizer="diff"):
    sync_device(device)
    t0 = time.perf_counter()
    # MPS generator works cleanly on CPU seed or device
    gen_dev = "cpu" if device.type == "mps" else device
    gen = torch.Generator(device=gen_dev).manual_seed(seed)
    with torch.inference_mode():
        plan_hi = pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=cfg,
            height=res,
            width=res,
            generator=gen,
        ).images[0]
    sync_device(device)
    t1 = time.perf_counter()

    if vectorizer == "diff":
        doc, v_stats = vectorize_image_diff(np.asarray(plan_hi, dtype=np.float32) / 255.0, device=device, cfg=DiffVectorizerConfig())
    else:
        doc, v_stats = vectorize_image(np.asarray(plan_hi, dtype=np.float32) / 255.0, VectorizerConfig(target_strokes=strokes))
    sync_device(device)
    t2 = time.perf_counter()

    timings = {
        "stage1_s": round(t1 - t0, 3),
        "stage2_vec_s": round(t2 - t1, 3),
        "total_s": round(t2 - t0, 3),
        "n_strokes": v_stats["n_strokes"],
        "json_kb": round(len(json.dumps(doc)) / 1024.0, 1),
    }
    return plan_hi, doc, timings


def render_docs_native(docs, svg2drawing_js, tmp_dir, size=256):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_js), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    imgs = []
    valid, invalid = 0, 0
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"paint_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png, "size": size}) + "\n")
            proc.stdin.flush()
            j = json.loads(proc.stdout.readline())
            if j.get("ok"):
                valid += 1
                im = Image.open(out_png).convert("RGB")
                if im.size != (size, size):
                    im = im.resize((size, size), Image.Resampling.LANCZOS)
                imgs.append(im)
            else:
                invalid += 1
                imgs.append(Image.new("RGB", (size, size), (0, 0, 0)))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs, {"valid": valid, "invalid": invalid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-dir", default=str(REPO_ROOT / "models" / "purebrush-unet"), help="Path to merged PureBrush UNet directory")
    ap.add_argument("--base-model", default="Lykon/dreamshaper-8")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--strokes", type=int, default=900)
    ap.add_argument("--vectorizer", default="diff", choices=["diff", "hybrid"], help="Stage-2 vectorizer: pure-brushstroke differentiable (diff) or fast hybrid (hybrid)")
    ap.add_argument("--skip-cpu-bench", action="store_true", help="Skip CPU timing pass")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--prompt", default="", help="Single prompt mode")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-plan", default="")
    ap.add_argument("--eval-minimal-pairs", default="", help="Run full 24-prompt e2e eval + latency benchmark")
    ap.add_argument("--svg2drawing", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()

    dev = pick_device(args.device)
    if dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
        torch.backends.cudnn.enabled = False
    dtype = torch.float16 if dev.type in ("cuda", "mps") else torch.float32

    if args.prompt:
        pipe = load_pipeline(args.unet_dir, args.base_model, dev, dtype)
        plan, doc, tm = generate_one(pipe, args.prompt, dev, res=args.res, steps=args.steps, cfg=args.cfg, strokes=args.strokes, seed=args.seed, vectorizer=args.vectorizer)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(doc))
        if args.out_plan:
            plan.save(args.out_plan)
        print(json.dumps(tm, indent=2), flush=True)
        return

    if not args.eval_minimal_pairs:
        ap.error("Provide either --prompt or --eval-minimal-pairs")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = json.loads(Path(args.eval_minimal_pairs).read_text())

    pipe = load_pipeline(args.unet_dir, args.base_model, dev, dtype)
    params = {
        "text_encoder_M": round(count_params(pipe.text_encoder) / 1e6, 2),
        "unet_M": round(count_params(pipe.unet) / 1e6, 2),
        "vae_decoder_M": round(count_params(pipe.vae.decoder) / 1e6, 2),
        "vectorizer_M": 0.0,
    }
    params["total_unique_inference_M"] = round(sum(params.values()), 2)
    params["fp16_mb_approx"] = round(params["total_unique_inference_M"] * 2.0, 1)

    # Warmup
    _, _, _ = generate_one(pipe, "A sailboat on a blue lake.", dev, res=args.res, steps=args.steps, cfg=args.cfg, strokes=args.strokes, seed=args.seed, vectorizer=args.vectorizer)

    plans, docs, slugs, gpu_tms = [], [], [], []
    for pair in mp["pairs"]:
        for side in ("a", "b"):
            slug = pair[side]["slug"]
            prompt = pair[side]["prompt"]
            pl, doc, tm = generate_one(pipe, prompt, dev, res=args.res, steps=args.steps, cfg=args.cfg, strokes=args.strokes, seed=args.seed, vectorizer=args.vectorizer)
            plans.append(pl)
            docs.append(doc)
            slugs.append(slug)
            gpu_tms.append(tm)
            (out_dir / f"{slug}.json").write_text(json.dumps(doc))

    with tempfile.TemporaryDirectory() as td:
        paints, val_st = render_docs_native(docs, args.svg2drawing, td, size=args.res)

    psnrs = []
    for pl, pt in zip(plans, paints):
        a = np.asarray(pl.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        b = np.asarray(pt.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        psnrs.append(float(-10.0 * math.log10(float(np.mean((a - b) ** 2)) + 1e-12)))

    # Contact sheet (12 rows x 4 cols: [Plan A | Paint A | Plan B | Paint B])
    tile, pad, lbl_h = 192, 6, 22
    n_pairs = len(mp["pairs"])
    sheet = Image.new("RGB", (4 * tile + 5 * pad, n_pairs * (tile + lbl_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for pi in range(n_pairs):
        ia, ib = 2 * pi, 2 * pi + 1
        y0 = pad + pi * (tile + lbl_h + pad)
        for ci, (im, lbl) in enumerate([
            (plans[ia], f"Plan: {slugs[ia][:22]}"),
            (paints[ia], f"Paint: {slugs[ia][:21]}"),
            (plans[ib], f"Plan: {slugs[ib][:22]}"),
            (paints[ib], f"Paint: {slugs[ib][:21]}"),
        ]):
            x0 = pad + ci * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + lbl_h))
            draw.text((x0 + 4, y0 + 4), lbl, fill=(235, 235, 240))
    sheet_path = out_dir / "e2e_minimal_pairs_sheet.jpg"
    sheet.save(sheet_path, format="JPEG", quality=86, optimize=True)

    # Warm batch-1 CPU latency measurement
    cpu_tm = {}
    if not args.skip_cpu_bench:
        del pipe
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        torch.set_num_threads(args.cpu_threads)
        pipe_cpu = load_pipeline(args.unet_dir, args.base_model, torch.device("cpu"), torch.float32)
        _, _, _ = generate_one(pipe_cpu, "Warmup prompt.", torch.device("cpu"), res=args.res, steps=args.steps, cfg=args.cfg, strokes=args.strokes, seed=args.seed, vectorizer=args.vectorizer)
        _, _, cpu_tm = generate_one(pipe_cpu, mp["pairs"][0]["a"]["prompt"], torch.device("cpu"), res=args.res, steps=args.steps, cfg=args.cfg, strokes=args.strokes, seed=args.seed, vectorizer=args.vectorizer)

    report = {
        "architecture": f"PureBrush (DreamShaper-8 + Hyper-SD 8-step merged @ {args.res} + TAESD + {args.vectorizer} native vectorizer)",
        "params_M": params,
        "res": args.res,
        "steps": args.steps,
        "cfg": args.cfg,
        "strokes_target": args.strokes,
        "plan_to_paint_psnr_mean": round(float(np.mean(psnrs)), 2),
        "plan_to_paint_psnr_median": round(float(np.median(psnrs)), 2),
        "plan_to_paint_psnr_p10": round(float(np.percentile(psnrs, 10)), 2),
        "valid_docs": val_st["valid"],
        "invalid_docs": val_st["invalid"],
        "gpu_stage1_mean_s": round(float(np.mean([t["stage1_s"] for t in gpu_tms])), 3),
        "gpu_vec_mean_s": round(float(np.mean([t["stage2_vec_s"] for t in gpu_tms])), 3),
        "gpu_e2e_mean_s": round(float(np.mean([t["total_s"] for t in gpu_tms])), 3),
        "cpu_warm_batch1_timing": cpu_tm,
        "sheet_path": str(sheet_path),
        "sheet_kb": round(sheet_path.stat().st_size / 1024.0, 1),
    }
    (out_dir / "e2e_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
