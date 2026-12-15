"""
End-to-End Option 2 Generator (paintgpt/generate_dual.py):
  Stage A (~0.2-0.4s GPU): Fast 2-4 step SD-Turbo painterly visual plan from text prompt
                           (or directly accepts any user-supplied --ref-image!).
  Stage B (~1.5-3.0s GPU): Dual-Mode PaintGPT-155M (tokenizer v3) cross-attends to SigLIP 2's
                           16x16 (256) spatial visual-plan patches + 64 text tokens and paints
                           the scene natively in version-1 drawing.js back-to-front!

Also supports --text-only for direct A/B comparison against the visual-plan pipeline.
Outputs:
  - <out_dir>/<slug>.json       (native version-1 drawing.js)
  - <out_dir>/<slug>_plan.png   (Stage-A visual plan)
  - <out_dir>/<slug>_paint.png  (Stage-B drawing.js render)
  - <out_dir>/dual_contact_sheet.jpg (compact < 1MB side-by-side contact sheet)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402
from paintgpt.tokenizer import PAD, decode_tokens  # noqa: E402
from paintgpt.train import (  # noqa: E402
    EVAL_PROMPTS,
    encode_images,
    encode_texts,
    get_siglip_vision_grid,
    pil_to_siglip_tensor,
)

PAINTERLY_SUFFIX = ", oil painting on canvas, expressive brushwork, rich lighting, museum fine art, borderless, full bleed, no picture frame"

UNSEEN_PROMPTS = [
    ("unseen_fox", "A red fox sitting in a snowy birch forest at golden hour."),
    ("unseen_gondola", "A Venetian gondola gliding down a sunlit canal lined with terracotta palazzos."),
    ("unseen_fisherman", "A weathered fisherman in a yellow raincoat mending nets on a wooden pier."),
    ("unseen_teapot", "A steaming copper teapot beside fresh lemons and blue ceramic cups on a linen tablecloth."),
    ("unseen_owl", "A great horned owl perched on a gnarled oak branch under a starry twilight sky."),
    ("unseen_windmill", "A medieval stone windmill overlooking a field of blooming purple lavender."),
    ("unseen_balloon", "A colorful hot air balloon drifting above misty autumn canyon cliffs."),
    ("unseen_cat", "A calico cat sleeping on a sunlit windowsill surrounded by potted terracotta plants."),
]


def load_paintgpt(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = PaintGPTConfig(**ck["cfg"])
    model = PaintGPT(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck.get("step", 0)


def render_via_node(docs, out_dir, slugs, svg2drawing_mjs):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_mjs), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    imgs = []
    try:
        for slug, doc in zip(slugs, docs):
            out_png = out_dir / f"{slug}_paint.png"
            proc.stdin.write(json.dumps({"doc": doc, "out_png": str(out_png)}) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"Render error on {slug}: {resp}")
            imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
    return imgs


@torch.inference_mode()
def generate_visual_plans(prompts, sd_model_id, steps, seed, device, dtype, style_suffix=PAINTERLY_SUFFIX):
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        sd_model_id,
        torch_dtype=dtype,
        variant="fp16" if dtype in (torch.float16, torch.bfloat16) else None,
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    plans = []
    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        gen = torch.Generator(device=device).manual_seed(seed + i)
        styled = p.rstrip(".") + style_suffix if style_suffix else p
        im = pipe(
            prompt=styled,
            num_inference_steps=steps,
            guidance_scale=0.0,
            height=512,
            width=512,
            generator=gen,
        ).images[0]
        plans.append(im.convert("RGB").resize((400, 400), Image.Resampling.LANCZOS))
    dt = time.perf_counter() - t0
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return plans, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to PaintGPT Dual-Mode v3 checkpoint (.pt)")
    ap.add_argument("--refiner-ckpt", default="", help="Optional Pass-2 9-ch Residual Refiner checkpoint (.pt)")
    ap.add_argument("--pass1-dir", default="", help="Optional dir with precomputed <slug>_plan.png, <slug>.json, <slug>_paint.png (skips SD-Turbo & Pass 1)")
    ap.add_argument("--refiner-max-tokens", type=int, default=1800)
    ap.add_argument("--refiner-temp", type=float, default=0.60)
    ap.add_argument("--refiner-passes", type=int, default=1, help="Number of iterative Pass-2 refinement loops (e.g. 2)")
    ap.add_argument("--refiner-best-of", type=int, default=1, help="Best-of-K reranking per refinement pass")
    ap.add_argument("--prompt-set", choices=["default", "unseen"], default="default")
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompt", default="", help="Single prompt (if empty, runs 8-prompt benchmark suite)")
    ap.add_argument("--ref-image", default="", help="Optional reference image path (bypasses SD-Turbo)")
    ap.add_argument("--sd-model", default="stabilityai/sd-turbo")
    ap.add_argument("--sd-steps", type=int, default=3)
    ap.add_argument("--style-suffix", default=PAINTERLY_SUFFIX)
    ap.add_argument("--text-only", action="store_true", help="Disable visual plan (pure text-only mode)")
    ap.add_argument("--temperature", type=float, default=0.72)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--cfg-scale", type=float, default=1.6)
    ap.add_argument("--max-tokens", type=int, default=6200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    amp_dtype = torch.float16 if is_volta else (torch.bfloat16 if device == "cuda" else torch.float32)

    if args.prompt:
        items = [("custom", args.prompt)]
    elif args.prompt_set == "unseen":
        items = list(UNSEEN_PROMPTS)
    else:
        items = list(EVAL_PROMPTS)
    slugs = [s for s, _ in items]
    prompts = [p for _, p in items]

    # Stage A: Visual Plan (either --pass1-dir, user --ref-image, or fast SD-Turbo)
    plans = None
    dt_plan = 0.0
    if args.pass1_dir:
        p1_dir = Path(args.pass1_dir)
        plans = [Image.open(p1_dir / f"{s}_plan.png").convert("RGB").resize((400, 400), Image.Resampling.LANCZOS) for s in slugs]
        for slug, im in zip(slugs, plans):
            im.save(out_dir / f"{slug}_plan.png")
        print(f"Loaded {len(plans)} precomputed visual plans from {p1_dir}", flush=True)
    elif not args.text_only:
        if args.ref_image:
            ref = Image.open(args.ref_image).convert("RGB").resize((400, 400), Image.Resampling.LANCZOS)
            plans = [ref] * len(prompts)
        else:
            sd_dtype = torch.float16 if device == "cuda" else torch.float32
            plans, dt_plan = generate_visual_plans(
                prompts, args.sd_model, args.sd_steps, args.seed, device, sd_dtype, args.style_suffix
            )
            for slug, im in zip(slugs, plans):
                im.save(out_dir / f"{slug}_plan.png")
            print(f"Stage A (SD-Turbo {args.sd_steps}-step): {len(plans)} plans in {dt_plan:.2f}s ({dt_plan/len(plans):.2f}s/img)", flush=True)

    # Load Dual-Mode PaintGPT first (or refiner directly if --pass1-dir skips Pass 1)
    if args.pass1_dir:
        p1_dir = Path(args.pass1_dir)
        docs = [json.loads((p1_dir / f"{s}.json").read_text()) for s in slugs]
        painted = [Image.open(p1_dir / f"{s}_paint.png").convert("RGB") for s in slugs]
        tok_counts = [0] * len(slugs)
        dt_paint = 0.0
        model = None
        ckpt_step = 0
        ck_meta = torch.load(args.refiner_ckpt or args.ckpt, map_location="cpu", weights_only=False)
        img_patches_meta = ck_meta["cfg"].get("img_patches", 256)
    else:
        model, ckpt_step = load_paintgpt(args.ckpt, device)
        img_patches_meta = getattr(model.cfg, "img_patches", 256)

    sig_ckpt = (
        "google/siglip2-so400m-patch14-384"
        if img_patches_meta == 729
        else "google/siglip2-so400m-patch14-224"
    )
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, dtype=torch.float32, local_files_only=True).to(device).eval()
    img_size, num_patches = get_siglip_vision_grid(sig_model.vision_model)
    print(f"Loaded SigLIP 2 (patches={num_patches}, siglip={sig_ckpt}) on {device} (amp={amp_dtype})", flush=True)

    # Encode conditioning
    t_f, t_m = encode_texts(sig_proc, sig_model.text_model, prompts, device)
    u_f, u_m = encode_texts(sig_proc, sig_model.text_model, [""] * len(prompts), device)
    if plans is not None:
        pix = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for im in plans], dim=0)
        has_img = torch.ones(len(plans), dtype=torch.bool)
        i_f, i_m = encode_images(sig_model.vision_model, pix, has_img, device, amp_dtype, num_patches=num_patches)
        pix_dev = pix.to(device) if (model is not None and getattr(model.cfg, "use_pixel_fpn", False)) else None
    else:
        i_f, i_m, pix_dev = None, None, None

    # Stage B: PaintGPT autoregressive vector generation (skip if loaded from --pass1-dir)
    if model is not None:
        torch.manual_seed(args.seed)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device == "cuda")):
            seqs = model.generate(
                t_f, t_m,
                uncond_feats=u_f, uncond_mask=u_m,
                img_feats=i_f, img_mask=i_m,
                pixel_values=pix_dev,
                max_new_tokens=min(args.max_tokens, model.cfg.max_seq_len - 16),
                temperature=args.temperature,
                top_p=args.top_p,
                cfg_scale=args.cfg_scale,
                use_grammar=True,
            )
        dt_paint = time.perf_counter() - t0
        seq_list = seqs.cpu().numpy().tolist()
        docs = [decode_tokens(s) for s in seq_list]
        tok_counts = [sum(1 for t in s if t != PAD) for s in seq_list]
        for slug, doc in zip(slugs, docs):
            (out_dir / f"{slug}.json").write_text(json.dumps(doc))

        painted = render_via_node(docs, out_dir, slugs, args.svg2drawing)
        print(f"Stage B (PaintGPT Pass 1): {len(docs)} paintings in {dt_paint:.2f}s ({dt_paint/len(docs):.2f}s/img)", flush=True)

    # Optional Stage C: Iterative Pass-2 Residual Detail Refiner (supports --refiner-passes N & --refiner-best-of K)
    if args.refiner_ckpt and plans is not None:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ref_model, ref_step = load_paintgpt(args.refiner_ckpt, device)
        ckpt_step = ref_step

        # Precompute target SigLIP 2 features once for fast Best-of-K reranking
        with torch.inference_mode():
            pl_in = sig_proc(images=plans, return_tensors="pt").to(device)
            pl_f_ref = sig_model.get_image_features(pixel_values=pl_in["pixel_values"].float())
            if not torch.is_tensor(pl_f_ref):
                pl_f_ref = pl_f_ref.pooler_output
            pl_f_ref = pl_f_ref.float() / pl_f_ref.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)

        def _score_against_plans(cand_imgs, plan_imgs):
            psnrs_c = []
            for p_im, c_im in zip(plan_imgs, cand_imgs):
                o_np = np.asarray(p_im.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                g_np = np.asarray(c_im.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                psnrs_c.append(float(-10.0 * np.log10(((o_np - g_np) ** 2).mean() + 1e-12)))
            with torch.inference_mode():
                c_in = sig_proc(images=cand_imgs, return_tensors="pt").to(device)
                c_f = sig_model.get_image_features(pixel_values=c_in["pixel_values"].float())
                if not torch.is_tensor(c_f):
                    c_f = c_f.pooler_output
                c_f = c_f.float() / c_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
                rcos_c = (c_f * pl_f_ref).sum(dim=-1).detach().cpu().numpy().tolist()
            return [0.55 * r + 0.45 * min(1.2, p / 25.0) for r, p in zip(rcos_c, psnrs_c)], psnrs_c, rcos_c

        cur_scores, _, _ = _score_against_plans(painted, plans)
        K = max(1, int(args.refiner_best_of))
        for pass_i in range(1, max(1, int(args.refiner_passes)) + 1):
            c_pix = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for im in painted], dim=0)
            pix_9ch = torch.cat([pix, c_pix, pix - c_pix], dim=1).to(device)
            t_r0 = time.perf_counter()

            best_docs = list(docs)
            best_imgs = list(painted)
            best_sc = list(cur_scores)
            pass_toks = args.refiner_max_tokens if pass_i == 1 else max(900, args.refiner_max_tokens // 2)

            for k_i in range(K):
                torch.manual_seed(args.seed + pass_i * 1000 + k_i * 97)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                    ref_seqs = ref_model.generate(
                        t_f, t_m,
                        uncond_feats=u_f, uncond_mask=u_m,
                        img_feats=i_f, img_mask=i_m,
                        pixel_values=pix_9ch,
                        max_new_tokens=min(pass_toks, ref_model.cfg.max_seq_len - 16),
                        temperature=args.refiner_temp if K == 1 else (args.refiner_temp + 0.08 * k_i),
                        top_p=args.top_p,
                        cfg_scale=args.cfg_scale,
                        use_grammar=True,
                    )
                ref_docs = [decode_tokens(s) for s in ref_seqs.cpu().numpy().tolist()]
                cand_docs = [
                    {"version": 1, "strokes": list(d1["strokes"]) + list(d2["strokes"])}
                    for d1, d2 in zip(docs, ref_docs)
                ]
                cand_slugs = [f"{s}_p{pass_i}k{k_i}" for s in slugs]
                cand_imgs = render_via_node(cand_docs, out_dir, cand_slugs, args.svg2drawing)
                sc_k, _, _ = _score_against_plans(cand_imgs, plans)
                for i_d in range(len(slugs)):
                    if sc_k[i_d] > best_sc[i_d] or (K == 1 and pass_i == 1):
                        best_sc[i_d] = sc_k[i_d]
                        best_docs[i_d] = cand_docs[i_d]
                        best_imgs[i_d] = cand_imgs[i_d]

            docs = best_docs
            painted = best_imgs
            cur_scores = best_sc
            dt_ref = time.perf_counter() - t_r0
            dt_paint += dt_ref
            print(
                f"Stage C Pass {pass_i}/{args.refiner_passes} (Bo{K}, step={ref_step}): "
                f"{dt_ref:.2f}s ({dt_ref/len(docs):.2f}s/img)",
                flush=True,
            )

        for slug, doc, im in zip(slugs, docs, painted):
            (out_dir / f"{slug}.json").write_text(json.dumps(doc))
            im.save(out_dir / f"{slug}_paint.png")

    # Score alignment with SigLIP 2
    with torch.inference_mode():
        tx_in = sig_proc(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        tx_f = sig_model.get_text_features(input_ids=tx_in["input_ids"])
        if not torch.is_tensor(tx_f):
            tx_f = tx_f.pooler_output
        tx_f = tx_f.float() / tx_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)

        im_in = sig_proc(images=painted, return_tensors="pt").to(device)
        im_f = sig_model.get_image_features(pixel_values=im_in["pixel_values"].float())
        if not torch.is_tensor(im_f):
            im_f = im_f.pooler_output
        im_f = im_f.float() / im_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        prompt_cos = (im_f * tx_f).sum(dim=-1).detach().cpu().numpy().tolist()

        recon_cos, psnrs = [], []
        if plans is not None:
            pl_in = sig_proc(images=plans, return_tensors="pt").to(device)
            pl_f = sig_model.get_image_features(pixel_values=pl_in["pixel_values"].float())
            if not torch.is_tensor(pl_f):
                pl_f = pl_f.pooler_output
            pl_f = pl_f.float() / pl_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            recon_cos = (im_f * pl_f).sum(dim=-1).detach().cpu().numpy().tolist()
            for pl, pa in zip(plans, painted):
                a = np.asarray(pl, dtype=np.float32) / 255.0
                b = np.asarray(pa.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                psnrs.append(float(-10.0 * np.log10(((a - b) ** 2).mean() + 1e-12)))

    # Build compact JPEG contact sheet (< 600 KB)
    tile = 240
    if plans is not None:
        rows_n = (len(slugs) + 1) // 2
        sheet = Image.new("RGB", (tile * 4, (tile + 24) * rows_n), (248, 248, 248))
        draw = ImageDraw.Draw(sheet)
        for i, (slug, pl, pa, pcos, rcos, psnr, tk, doc) in enumerate(
            zip(slugs, plans, painted, prompt_cos, recon_cos, psnrs, tok_counts, docs)
        ):
            r_i, c_pair = divmod(i, 2)
            x0, y0 = c_pair * (tile * 2), r_i * (tile + 24)
            sheet.paste(pl.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 24))
            sheet.paste(pa.resize((tile, tile), Image.Resampling.LANCZOS), (x0 + tile, y0 + 24))
            draw.text(
                (x0 + 4, y0 + 5),
                f"{slug} | PSNR={psnr:.1f}dB rcos={rcos:.3f} pcos={pcos:.3f} s={len(doc['strokes'])}",
                fill=(20, 20, 20),
            )
    else:
        cols_n = min(4, len(slugs))
        rows_n = (len(slugs) + cols_n - 1) // cols_n
        sheet = Image.new("RGB", (tile * cols_n, (tile + 24) * rows_n), (248, 248, 248))
        draw = ImageDraw.Draw(sheet)
        for i, (slug, pa, pcos, tk, doc) in enumerate(zip(slugs, painted, prompt_cos, tok_counts, docs)):
            r_i, c_i = divmod(i, cols_n)
            x0, y0 = c_i * tile, r_i * (tile + 24)
            sheet.paste(pa.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 24))
            draw.text((x0 + 4, y0 + 5), f"{slug} | pcos={pcos:.3f} s={len(doc['strokes'])} t={tk}", fill=(20, 20, 20))

    sheet_path = out_dir / "dual_contact_sheet.jpg"
    sheet.save(sheet_path, quality=90, optimize=True)
    summary = {
        "ckpt_step": ckpt_step,
        "mode": "text_only" if args.text_only else ("ref_image" if args.ref_image else f"sd_turbo_{args.sd_steps}step"),
        "mean_prompt_cos": round(float(np.mean(prompt_cos)), 4),
        "mean_recon_cos": round(float(np.mean(recon_cos)), 4) if recon_cos else None,
        "mean_psnr": round(float(np.mean(psnrs)), 2) if psnrs else None,
        "plan_s_per_img": round(dt_plan / len(prompts), 2) if plans else 0.0,
        "paint_s_per_img": round(dt_paint / len(prompts), 2),
        "sheet": str(sheet_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
