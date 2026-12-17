"""
Benchmark Tier B (BK-SDM-Tiny + TAESD, ~385M) vs. Tier C (SD-Turbo + TAESD, ~985M)
paired with our 0-parameter deterministic native vectorizer (plan_vectorizer.py Det-512)
across all 12 unseen minimal pairs (24 prompts) from eval/minimal_pair_prompts.json.

Outputs:
  - Exact unique inference parameter counts & FP16 footprint
  - Synchronized GPU (V100) and warm 4-thread CPU latency (Stage 1 + Det-512)
  - Matched-reference Plan->Paint native drawing.js PSNR & 100% validateDrawing check
  - Compact <2MB side-by-side contact sheet across all 24 minimal-pair prompts:
      [Tier B Plan | Tier B Paint (Det-512) | Tier C Plan | Tier C Paint (Det-512)]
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
from diffusers import AutoPipelineForText2Image, AutoencoderTiny, DPMSolverMultistepScheduler, StableDiffusionPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def compute_psnr(a_pil, b_pil):
    a = np.asarray(a_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    b = np.asarray(b_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return float(-10.0 * math.log10(float(np.mean((a - b) ** 2)) + 1e-12))


def render_docs_native(docs, svg2drawing_js, tmp_dir, size=256):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_js), "--render-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    imgs = []
    valid, invalid = 0, 0
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"d_{i:04d}.png")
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


def load_tier_b(device, dtype):
    pipe = StableDiffusionPipeline.from_pretrained(
        "nota-ai/bk-sdm-tiny", torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    )
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    return pipe


def load_tier_c(device, dtype):
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=dtype, variant="fp16" if dtype == torch.float16 else None,
        safety_checker=None, requires_safety_checker=False,
    )
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(device)
    return pipe


def get_param_breakdown(pipe):
    t_m = count_params(pipe.text_encoder) / 1e6
    u_m = count_params(pipe.unet) / 1e6
    v_dec = pipe.vae.decoder if hasattr(pipe.vae, "decoder") else pipe.vae
    d_m = count_params(v_dec) / 1e6
    tot = t_m + u_m + d_m
    return {
        "text_encoder_M": round(t_m, 2),
        "unet_M": round(u_m, 2),
        "vae_decoder_M": round(d_m, 2),
        "vectorizer_M": 0.0,
        "total_inference_M": round(tot, 2),
        "fp16_mb_approx": round(tot * 2.0, 1),
    }


@torch.inference_mode()
def run_pipe_one(pipe, prompt, steps, cfg, device, seed=2026):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = pipe(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=cfg,
        height=512,
        width=512,
        generator=gen,
    ).images[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    return out.resize((256, 256), Image.Resampling.LANCZOS), dt


def eval_tier(name, loader_fn, prompts, steps, cfg, svg2drawing, vec_cfg, gpu_dev, gpu_dtype, cpu_threads):
    print(f"=== Evaluating {name} (steps={steps}, cfg={cfg}) ===", flush=True)
    pipe = loader_fn(gpu_dev, gpu_dtype)
    params = get_param_breakdown(pipe)
    print(f"  {name} params: {params}", flush=True)

    # Warmup GPU
    _, _ = run_pipe_one(pipe, "A sailboat on a blue lake.", steps, cfg, gpu_dev, seed=2026)

    plans, gpu_s1_times = [], []
    for i, p in enumerate(prompts):
        im, dt = run_pipe_one(pipe, p, steps, cfg, gpu_dev, seed=2026)
        plans.append(im)
        gpu_s1_times.append(dt)

    # Vectorize all 24 plans with Det-512
    docs, vec_times = [], []
    for im in plans:
        arr = np.asarray(im, dtype=np.float32) / 255.0
        doc, st = vectorize_image(arr, vec_cfg)
        docs.append(doc)
        vec_times.append(st["time_s"])

    with tempfile.TemporaryDirectory() as td:
        paints, val_st = render_docs_native(docs, svg2drawing, td)

    psnrs = [compute_psnr(plans[i], paints[i]) for i in range(len(plans))]

    # Warm CPU timing (4 threads, batch-1)
    del pipe
    if gpu_dev.type == "cuda":
        torch.cuda.empty_cache()
    torch.set_num_threads(cpu_threads)
    pipe_cpu = loader_fn(torch.device("cpu"), torch.float32)
    _, _ = run_pipe_one(pipe_cpu, "Warmup prompt.", steps, cfg, torch.device("cpu"), seed=2026)
    _, cpu_s1_dt = run_pipe_one(prompts[0], prompts[0], steps, cfg, torch.device("cpu"), seed=2026) if False else run_pipe_one(pipe_cpu, prompts[0], steps, cfg, torch.device("cpu"), seed=2026)
    del pipe_cpu

    stats = {
        "steps": steps,
        "cfg": cfg,
        "params": params,
        "gpu_stage1_mean_s": round(float(np.mean(gpu_s1_times)), 3),
        "cpu_stage1_warm_s": round(float(cpu_s1_dt), 3),
        "vec_det512_mean_s": round(float(np.mean(vec_times)), 3),
        "gpu_e2e_mean_s": round(float(np.mean(gpu_s1_times) + np.mean(vec_times)), 3),
        "cpu_e2e_warm_s": round(float(cpu_s1_dt + np.mean(vec_times)), 3),
        "plan_to_paint_psnr_mean": round(float(np.mean(psnrs)), 2),
        "plan_to_paint_psnr_median": round(float(np.median(psnrs)), 2),
        "plan_to_paint_psnr_p10": round(float(np.percentile(psnrs, 10)), 2),
        "valid_docs": val_st["valid"],
        "invalid_docs": val_st["invalid"],
    }
    print(f"  {name} stats: {stats}", flush=True)
    return plans, paints, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--vec-strokes", type=int, default=512)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = json.loads(Path(args.minimal_pairs).read_text())

    prompts, slugs = [], []
    for pair in mp["pairs"]:
        for side in ("a", "b"):
            # Append light painterly cue so zero-shot SD outputs paintings rather than photos
            prompts.append(pair[side]["prompt"])
            slugs.append(pair[side]["slug"])

    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_volta = (gpu_dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    gpu_dtype = torch.float16 if gpu_dev.type == "cuda" else torch.float32
    vec_cfg = VectorizerConfig(target_strokes=args.vec_strokes)

    print("step 1/3 | Benchmarking Tier B (BK-SDM-Tiny + TAESD, 15 steps)...", flush=True)
    b_plans, b_paints, b_stats = eval_tier(
        "tier_b_bk_sdm_tiny", load_tier_b, prompts, steps=15, cfg=7.5,
        svg2drawing=args.svg2drawing, vec_cfg=vec_cfg,
        gpu_dev=gpu_dev, gpu_dtype=gpu_dtype, cpu_threads=args.cpu_threads,
    )

    print("step 2/3 | Benchmarking Tier C (SD-Turbo + TAESD, 4 steps)...", flush=True)
    c_plans, c_paints, c_stats = eval_tier(
        "tier_c_sd_turbo", load_tier_c, prompts, steps=4, cfg=0.0,
        svg2drawing=args.svg2drawing, vec_cfg=vec_cfg,
        gpu_dev=gpu_dev, gpu_dtype=gpu_dtype, cpu_threads=args.cpu_threads,
    )

    # Build side-by-side contact sheet (24 rows x 4 cols: [B Plan | B Paint | C Plan | C Paint])
    print("step 3/3 | Building side-by-side contact sheet...", flush=True)
    tile, pad, lbl_h, left_w = 160, 6, 22, 165
    n_rows = len(prompts)
    sheet = Image.new("RGB", (left_w + 4 * (tile + pad) + pad, lbl_h + n_rows * (tile + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    cols = ["Tier B: BK-SDM Plan", "Tier B: Native Paint", "Tier C: SD-Turbo Plan", "Tier C: Native Paint"]
    for ci, cl in enumerate(cols):
        draw.text((left_w + pad + ci * (tile + pad) + 4, 4), cl, fill=(235, 235, 240))
    for r in range(n_rows):
        y0 = lbl_h + pad + r * (tile + pad)
        draw.text((6, y0 + 6), slugs[r][:22], fill=(230, 230, 240))
        draw.text((6, y0 + 24), prompts[r][:22], fill=(175, 175, 190))
        draw.text((6, y0 + 40), prompts[r][22:44], fill=(175, 175, 190))
        for ci, im in enumerate([b_plans[r], b_paints[r], c_plans[r], c_paints[r]]):
            x0 = left_w + pad + ci * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0))

    sheet_path = out_dir / "bench_tier_bc_minimal_pairs.jpg"
    sheet.save(sheet_path, format="JPEG", quality=85, optimize=True)

    report = {
        "tier_b_bk_sdm_tiny": b_stats,
        "tier_c_sd_turbo": c_stats,
        "sheet_path": str(sheet_path),
        "sheet_kb": round(sheet_path.stat().st_size / 1024.0, 1),
    }
    (out_dir / "bench_tier_bc_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
