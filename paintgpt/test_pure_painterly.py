"""
Fast 2-minute focused visual test on the 4 hardest focal subjects (fox, owl, copper teapot, robin):
Compares at FULL 384x384 resolution:
  [Stage-1 Plan | Current L1-Poly+224-Stroke diff_vec | Pure Coarse-to-Fine 850-Stroke Painterly]

Eliminates jagged k-means L1 polygon slabs completely and paints purely with 4 coarse-to-fine
differentiable Catmull-Rom brushstroke stages matching drawing.js v1 semantics:
  - Stage 1 (broad washes): 100 strokes, weights {7, 20}, soft
  - Stage 2 (mid brushwork): 180 strokes, weights {3, 7}
  - Stage 3 (fine detail): 250 strokes, weights {1, 3}
  - Stage 4 (micro focal liner): 320 strokes, weight=1, pressure in [0.15, 0.65]
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny, DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.diff_vectorizer import (  # noqa: E402
    DISCRETE_WEIGHTS,
    DiffVectorizerConfig,
    _catmull_rom_samples,
    _make_grid,
    _render_strokes_diff,
    _sobel_grads,
    vectorize_image_diff,
)
from paintgpt.plan_vectorizer import (  # noqa: E402
    compute_focal_weight,
    compute_pseudo_depth,
    fit_layer0_background,
    rasterize_stroke_inplace,
    rgb_to_hex,
)


def init_pure_strokes(target_np, base_np, n_strokes, stage_name, device, seed, weight_map_np):
    H, W, _ = target_np.shape
    err = np.abs(target_np - base_np).mean(axis=-1)
    if weight_map_np is not None:
        err = err * weight_map_np
    gray_u8 = cv2.cvtColor((target_np * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gx_img = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy_img = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(gx_img * gx_img + gy_img * gy_img)
    edge_mag = edge_mag / max(1e-4, float(edge_mag.max()))

    rng = np.random.default_rng(seed)
    ctrls, cols, w_logits, softs, alps, press = [], [], [], [], [], []
    err_work = err.copy()

    for idx_s in range(n_strokes):
        if stage_name in ("fine", "micro") and idx_s < int(0.65 * n_strokes):
            score_map = (err_work * (0.20 + 2.5 * edge_mag)) ** 2
        else:
            score_map = err_work ** 2
        p = score_map.ravel()
        if p.sum() < 1e-8:
            yi, xi = int(rng.integers(0, H)), int(rng.integers(0, W))
        else:
            idx = int(rng.choice(len(p), p=p / p.sum()))
            yi, xi = divmod(idx, W)

        x, y = (xi + 0.5) * 100.0 / W, (yi + 0.5) * 100.0 / H
        ang = math.atan2(float(gx_img[yi, xi]), -float(gy_img[yi, xi]))

        if stage_name == "broad":
            span = float(rng.uniform(12.0, 26.0))
            w_logits.append([-5.0, -3.0, 1.5, 1.0])  # {7, 20}
            softs.append(0.45)
            alps.append(0.68)
            press.append(1.0)
            rad = 9.0
        elif stage_name == "mid":
            span = float(rng.uniform(4.5, 11.0))
            w_logits.append([-4.0, 1.5, 1.0, -5.0])  # {3, 7}
            softs.append(0.24)
            alps.append(0.72)
            press.append(1.0)
            rad = 4.5
        elif stage_name == "fine":
            span = float(rng.uniform(1.8, 5.2))
            w_logits.append([1.5, 1.0, -5.0, -6.0])  # {1, 3}
            softs.append(0.10)
            alps.append(0.85)
            press.append(1.0)
            rad = 2.4
        else:  # micro: ultra-short tiny dabs & crisp hairlines for 2-3px eyes, pupils, noses, highlights
            span = float(rng.uniform(0.35, 1.8))
            w_logits.append([4.0, -5.0, -6.0, -6.0])  # {1}
            softs.append(0.0)
            alps.append(0.95)
            press.append(0.25)
            rad = 1.2

        dx, dy = math.cos(ang) * span * 0.5, math.sin(ang) * span * 0.5
        ctrls.append([
            [x - dx, y - dy],
            [x - dx * 0.33, y - dy * 0.33],
            [x + dx * 0.33, y + dy * 0.33],
            [x + dx, y + dy],
        ])
        cols.append(target_np[yi, xi])
        yy, xx = np.ogrid[:H, :W]
        err_work *= 1.0 - 0.72 * np.exp(-((yy - yi) ** 2 + (xx - xi) ** 2) / (2.0 * rad * rad))

    return (
        torch.tensor(ctrls, dtype=torch.float32, device=device),
        torch.tensor(np.array(cols), dtype=torch.float32, device=device),
        torch.tensor(w_logits, dtype=torch.float32, device=device),
        torch.tensor(softs, dtype=torch.float32, device=device),
        torch.tensor(alps, dtype=torch.float32, device=device),
        torch.tensor(press, dtype=torch.float32, device=device),
    )


def optimize_pure_stage(target_np, base_np, n_strokes, steps, stage_name, layer_idx, device, seed, weight_map_np):
    H, W, _ = target_np.shape
    target_t = torch.from_numpy(target_np).to(device)
    base_t = torch.from_numpy(base_np).to(device)
    w_spatial = torch.from_numpy(weight_map_np).to(device).unsqueeze(-1) if weight_map_np is not None else None
    grid_flat = _make_grid(H, device)
    w_table = torch.tensor(DISCRETE_WEIGHTS, dtype=torch.float32, device=device) * 0.5

    c0, col0, wl0, s0, a0, p0 = init_pure_strokes(target_np, base_np, n_strokes, stage_name, device, seed, weight_map_np)
    ctrl = torch.nn.Parameter(c0)
    col_logit = torch.nn.Parameter(torch.logit(col0.clamp(0.03, 0.97)))
    w_logit = torch.nn.Parameter(wl0)
    alpha_logit = torch.nn.Parameter(torch.logit(a0.clamp(0.05, 0.97)))
    soft_logit = torch.nn.Parameter(torch.logit(s0.clamp(0.03, 0.97))) if stage_name in ("broad", "mid", "fine") else None
    press_logit = torch.nn.Parameter(torch.logit(p0.clamp(0.10, 0.95))) if stage_name == "micro" else None

    lr_c = {"broad": 1.2, "mid": 0.90, "fine": 0.65, "micro": 0.40}[stage_name]
    opt_params = [
        {"params": [ctrl], "lr": lr_c},
        {"params": [col_logit, alpha_logit], "lr": 0.14},
    ]
    if stage_name != "micro":
        opt_params.append({"params": [w_logit], "lr": 0.15})
    if soft_logit is not None:
        opt_params.append({"params": [soft_logit], "lr": 0.12})
    if press_logit is not None:
        opt_params.append({"params": [press_logit], "lr": 0.15})

    opt = torch.optim.Adam(opt_params)
    t_pool = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 4)
    tgx1, tgy1 = _sobel_grads(target_t)
    t_half = F.avg_pool2d(target_t.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
    tgx2, tgy2 = _sobel_grads(t_half)

    w_masks = {
        "broad": [-1e4, -1e4, 0.0, 0.0],
        "mid": [-1e4, 0.0, 0.0, -1e4],
        "fine": [0.0, 0.0, -1e4, -1e4],
        "micro": [0.0, -1e4, -1e4, -1e4],
    }
    w_mask = torch.tensor(w_masks[stage_name], device=device)
    soft_zeros = torch.zeros(n_strokes, device=device)
    chunk = 24 if H <= 160 else 16

    for step_i in range(steps):
        opt.zero_grad(set_to_none=True)
        c_pts = ctrl.clamp(0.5, 99.5)
        cols = torch.sigmoid(col_logit)
        if stage_name == "micro":
            p_val = 0.08 + 0.85 * torch.sigmoid(press_logit)
            rads = 0.5 * (0.2 + 0.8 * p_val)
        else:
            probs = F.softmax(w_logit + w_mask, dim=-1)
            hard = F.one_hot(probs.argmax(dim=-1), num_classes=4).float()
            rads = ((hard - probs.detach() + probs) * w_table).sum(dim=-1)
        softs = torch.sigmoid(soft_logit) if soft_logit is not None else soft_zeros
        alps = torch.sigmoid(alpha_logit)

        pred = _render_strokes_diff(
            grid_flat, H, W, c_pts, cols, alps, rads, softs, base_t,
            use_pressure=(stage_name == "micro"), chunk=chunk,
        )
        diff = (pred - target_t).abs()
        loss_fine = (diff * w_spatial).mean() if w_spatial is not None else diff.mean()
        p_pool = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 4)
        loss_coarse = (p_pool - t_pool).abs().mean()
        d2 = (c_pts[:, 2:] - 2.0 * c_pts[:, 1:-1] + c_pts[:, :-2]).pow(2).mean()

        if stage_name in ("fine", "micro"):
            pgx1, pgy1 = _sobel_grads(pred)
            p_half = F.avg_pool2d(pred.permute(2, 0, 1).unsqueeze(0), 2).squeeze(0).permute(1, 2, 0)
            pgx2, pgy2 = _sobel_grads(p_half)
            le1 = ((pgx1 - tgx1).abs().mean() + (pgy1 - tgy1).abs().mean()) * 0.25
            le2 = ((pgx2 - tgx2).abs().mean() + (pgy2 - tgy2).abs().mean()) * 0.25
            ew = 0.60 if stage_name == "micro" else 0.40
            loss = loss_fine + 0.12 * loss_coarse + ew * (0.65 * le1 + 0.35 * le2) + 1e-4 * d2
        else:
            loss = loss_fine + 0.25 * loss_coarse + 1e-4 * d2
        loss.backward()
        opt.step()

    strokes = []
    with torch.no_grad():
        c_pts = ctrl.clamp(0.5, 99.5)
        cols = torch.sigmoid(col_logit)
        alps = torch.sigmoid(alpha_logit)
        softs = torch.sigmoid(soft_logit) if soft_logit is not None else soft_zeros
        if stage_name == "micro":
            p_val = 0.08 + 0.85 * torch.sigmoid(press_logit)
            rads = 0.5 * (0.2 + 0.8 * p_val)
        else:
            w_idx_t = (w_logit + w_mask).argmax(dim=-1)
            rads = w_table[w_idx_t]
        final_pred = _render_strokes_diff(
            grid_flat, H, W, c_pts, cols, alps, rads, softs, base_t,
            use_pressure=(stage_name == "micro"), chunk=chunk,
        ).clamp(0.0, 1.0).cpu().numpy()

        c_np = c_pts.cpu().numpy()
        col_np = cols.cpu().numpy()
        w_idx = (w_logit + w_mask).argmax(dim=-1).cpu().numpy()
        soft_np = softs.cpu().numpy()
        alp_np = alps.cpu().numpy()
        p_np = (0.08 + 0.85 * torch.sigmoid(press_logit)).cpu().numpy() if press_logit is not None else None

        for i in range(n_strokes):
            pts = [[round(float(x), 2), round(float(y), 2)] for x, y in c_np[i]]
            length = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(3))
            if (length < 0.12 if stage_name == "micro" else length < 0.40) or alp_np[i] < 0.08:
                continue
            s = {
                "color": rgb_to_hex(col_np[i]),
                "weight": 1 if stage_name == "micro" else int(DISCRETE_WEIGHTS[int(w_idx[i])]),
                "brush": "curved",
                "points": pts,
                "layer": layer_idx,
            }
            if p_np is not None:
                pv = round(float(p_np[i]), 2)
                s["pressure"] = [pv, pv, pv, pv]
            if soft_np[i] >= 0.08:
                s["softness"] = round(float(soft_np[i]), 2)
            if alp_np[i] <= 0.95:
                s["opacity"] = round(float(alp_np[i]), 2)
            strokes.append(s)
    return strokes, final_pred


def vectorize_pure_painterly(target_rgb: np.ndarray, device: torch.device):
    t0 = time.perf_counter()
    target_256 = cv2.resize(target_rgb.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    target_128 = cv2.resize(target_rgb.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA)
    depth_128 = compute_pseudo_depth(target_128)
    focal_128 = compute_focal_weight(target_128, boost=1.4)
    focal_256 = compute_focal_weight(target_256, boost=1.8)

    bg_col = np.median(target_128.reshape(-1, 3), axis=0)
    bg_hex = rgb_to_hex(bg_col)
    cur_128 = np.broadcast_to(bg_col[None, None, :], (128, 128, 3)).copy()
    all_strokes = []

    # Layer 0: horizon split only
    for f in fit_layer0_background(target_128, depth_128):
        all_strokes.append(f)
        rasterize_stroke_inplace(cur_128, f)

    # Stage 1 (broad soft washes @ 128 -> fast!)
    s1, cur_128 = optimize_pure_stage(target_128, cur_128, 100, 50, "broad", 0, device, 10, focal_128)
    all_strokes.extend(s1)

    # Stage 2 (mid soft-blended brushwork @ 128 -> fast!)
    s2, cur_128 = optimize_pure_stage(target_128, cur_128, 180, 55, "mid", 1, device, 20, focal_128)
    all_strokes.extend(s2)

    target_192 = cv2.resize(target_rgb.astype(np.float32), (192, 192), interpolation=cv2.INTER_AREA)
    focal_192 = compute_focal_weight(target_192, boost=2.0)
    cur_192 = cv2.resize(cur_128, (192, 192), interpolation=cv2.INTER_LINEAR)

    # Stage 3 (fine feathered brushwork @ 192 -> 1.8x faster than 256!)
    s3, cur_192 = optimize_pure_stage(target_192, cur_192, 240, 55, "fine", 2, device, 30, focal_192)
    all_strokes.extend(s3)

    cur_256 = cv2.resize(cur_192, (256, 256), interpolation=cv2.INTER_LINEAR)

    # Stage 4 (micro tiny-dab focal liner @ 256, span=0.35..1.8, weight=1, pressure=0.08..0.93)
    s4, cur_256 = optimize_pure_stage(target_256, cur_256, 380, 65, "micro", 2, device, 40, focal_256)
    all_strokes.extend(s4)

    dt = time.perf_counter() - t0
    return {"version": 1, "background": bg_hex, "strokes": all_strokes}, {"time_s": round(dt, 2), "n_strokes": len(all_strokes)}


def render_native(docs, svg2drawing, tmp_dir, size=384):
    proc = subprocess.Popen(
        ["node", str(svg2drawing), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    imgs = []
    try:
        for i, d in enumerate(docs):
            p = str(Path(tmp_dir) / f"p_{i:02d}.png")
            proc.stdin.write(json.dumps({"doc": d, "out_png": p, "size": size}) + "\n")
            proc.stdin.flush()
            j = json.loads(proc.stdout.readline())
            imgs.append(Image.open(p).convert("RGB").resize((size, size), Image.Resampling.LANCZOS) if j.get("ok") else Image.new("RGB", (size, size)))
    finally:
        proc.stdin.close()
        proc.wait(timeout=30)
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet-dir", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
        torch.backends.cudnn.enabled = False

    unet = UNet2DConditionModel.from_pretrained(args.unet_dir, torch_dtype=torch.float16)
    pipe = StableDiffusionPipeline.from_pretrained(
        "nota-ai/bk-sdm-tiny", unet=unet, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
    )
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    pipe = pipe.to(dev)

    mp = json.loads(Path(args.minimal_pairs).read_text())
    target_slugs = {"mp_fox_snow", "mp_owl_snow", "mp_copper_teapot", "mp_branch_with_robin"}
    items = []
    for pair in mp["pairs"]:
        for side in ("a", "b"):
            if pair[side]["slug"] in target_slugs:
                items.append((pair[side]["slug"], pair[side]["prompt"]))

    plans = []
    with torch.inference_mode():
        for slug, prompt in items:
            gen = torch.Generator(device=dev).manual_seed(2026)
            im = pipe(prompt=prompt, num_inference_steps=12, guidance_scale=7.5, height=384, width=384, generator=gen).images[0]
            plans.append(im)
    del pipe
    torch.cuda.empty_cache()

    old_docs, new_docs, stats = [], [], []
    for (slug, _), pl in zip(items, plans):
        arr = np.asarray(pl, dtype=np.float32) / 255.0
        od, ost = vectorize_image_diff(arr, dev, DiffVectorizerConfig())
        nd, nst = vectorize_pure_painterly(arr, dev)
        old_docs.append(od)
        new_docs.append(nd)
        stats.append({"slug": slug, "old": ost, "pure_840": nst})

    with tempfile.TemporaryDirectory() as td:
        old_imgs = render_native(old_docs, args.svg2drawing, td, size=384)
        new_imgs = render_native(new_docs, args.svg2drawing, td, size=384)

    # Compute PSNR & build full 384x384 side-by-side comparison!
    tile, pad, lbl_h = 384, 8, 28
    sheet = Image.new("RGB", (3 * tile + 4 * pad, len(items) * (tile + lbl_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, ((slug, _), pl, oi, ni) in enumerate(zip(items, plans, old_imgs, new_imgs)):
        a = np.asarray(pl.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        bo = np.asarray(oi.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        bn = np.asarray(ni.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        po = round(float(-10.0 * math.log10(float(np.mean((a - bo) ** 2)) + 1e-12)), 2)
        pn = round(float(-10.0 * math.log10(float(np.mean((a - bn) ** 2)) + 1e-12)), 2)
        stats[i]["old_psnr"] = po
        stats[i]["pure_840_psnr"] = pn
        y0 = pad + i * (tile + lbl_h + pad)
        for ci, (im, lbl) in enumerate([
            (pl, f"Plan: {slug}"),
            (oi, f"Old Poly+224: {po:.2f} dB ({stats[i]['old']['n_strokes']} st)"),
            (ni, f"Pure 840-Stroke: {pn:.2f} dB ({stats[i]['pure_840']['n_strokes']} st, {stats[i]['pure_840']['time_s']}s)"),
        ]):
            x0 = pad + ci * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + lbl_h))
            draw.text((x0 + 6, y0 + 6), lbl, fill=(235, 235, 240))

    sheet.save(out_dir / "pure_painterly_4subjects_384.jpg", format="JPEG", quality=90, optimize=True)
    (out_dir / "pure_painterly_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
