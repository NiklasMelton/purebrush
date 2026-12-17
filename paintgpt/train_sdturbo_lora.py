"""
PaintGPT v3 Stage-1 Trainer: 4-Step Turbo-Preserving Painterly + Spatial LoRA on SD-Turbo.

Trains rank-32 LoRA adapters (pure PyTorch, zero peft dependency) on stabilityai/sd-turbo's UNet
at native 512x512 over our 221,287 dHash-deduped paintings while PRESERVING 4-step inference:
  - Samples ONLY the exact 4 SD-Turbo inference timesteps [249, 499, 749, 999]
  - Combines epsilon MSE + direct predicted-x0 L1 loss for crisp 4-step painterly output
  - Eliminates SD-Turbo's oversharpened photographic grain -> cohesive oil/gouache brushwork
  - 4x horizontal spatial-caption upsampling (left/right) + synchronized horizontal flip
  - Strips verbose "The painting depicts/features..." boilerplate 60% of the time
  - Live validation every 1,500 steps on all 24 unseen minimal pairs rendered via diff_vectorizer.py!
  - Exports merged vanilla diffusers UNet (`unet_merged_best/`) -> 0 extra inference params!

Preemption-safe (requeue): atomic checkpoint_latest.pt + auto-resume. Volta-safe DDP (gloo on SM<80).
"""
import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from diffusers import AutoPipelineForText2Image, AutoencoderTiny, DDPMScheduler, UNet2DConditionModel

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.diff_vectorizer import DiffVectorizerConfig, vectorize_image_diff  # noqa: E402
from paintgpt.tokenizer import apply_image_augmentation, swap_left_right_text  # noqa: E402
from paintgpt.train_tier_b_lora import (  # noqa: E402
    LoRALinear,
    SPATIAL_RE,
    atomic_save,
    clean_caption,
    get_lora_state_dict,
    inject_unet_lora,
    load_lora_state_dict,
)


TURBO_TIMESTEPS = [249, 499, 749, 999]


@torch.no_grad()
def export_merged_unet_sdturbo(base_model_id: str, lora_sd: dict, rank: int, alpha: float, out_dir: Path) -> None:
    import shutil
    unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet", torch_dtype=torch.float16, variant="fp16")
    inject_unet_lora(unet, rank=rank, alpha=alpha)
    load_lora_state_dict(unet, lora_sd)
    for name, mod in list(unet.named_modules()):
        if isinstance(mod, LoRALinear):
            parent_name, attr = name.rsplit(".", 1)
            parent = unet.get_submodule(parent_name)
            lin = mod.base
            lin.weight.copy_(mod.merged_weight())
            setattr(parent, attr, lin)
    tmp_dir = out_dir.parent / (out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    unet.save_pretrained(str(tmp_dir))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(str(tmp_dir), str(out_dir))


class TurboPaintingDataset(Dataset):
    def __init__(self, rows, img_bin, img_idx_map, res=512, augment=True):
        self.rows = rows
        self.img_bin = img_bin
        self.img_idx_map = img_idx_map
        self.res = res
        self.augment = augment
        self._fd = None

    def _get_fd(self):
        if self._fd is None:
            self._fd = os.open(self.img_bin, os.O_RDONLY)
        return self._fd

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rid, cs, cm, cd, is_spatial = self.rows[idx]
        off, ln = self.img_idx_map[rid]
        raw = os.pread(self._get_fd(), ln, off)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if im.size != (self.res, self.res):
            im = im.resize((self.res, self.res), Image.Resampling.LANCZOS)

        rng = np.random.default_rng()
        if self.augment:
            if is_spatial and float(rng.random()) < 0.80:
                cap = cd or cm or cs
            else:
                u = float(rng.random())
                cap = cs if u < 0.20 else (cm if u < 0.50 else cd)
            cap = clean_caption(cap, strip_prob=0.60, rng=rng)
            do_flip = bool(rng.random() < 0.5)
            if do_flip:
                cap = swap_left_right_text(cap)
                im = apply_image_augmentation(im, {"do_flip": True, "do_col": False, "dh": 0.0, "ds": 1.0, "dv": 1.0})
        else:
            cap = clean_caption(cm or cd or cs, strip_prob=0.50, rng=rng)

        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()), cap


def render_docs_native(docs, svg2drawing_js, tmp_dir, size=384):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_js), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    imgs = []
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"v3_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png, "size": size}) + "\n")
            proc.stdin.flush()
            j = json.loads(proc.stdout.readline())
            im = Image.open(out_png).convert("RGB") if j.get("ok") else Image.new("RGB", (size, size), (0, 0, 0))
            if im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            imgs.append(im)
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs


def evaluate_minimal_pairs_v3(
    base_model_id, ema_lora_sd, rank, alpha, mp_json_path, svg2drawing_js, out_jpg, device, dtype, res=512
):
    pipe = AutoPipelineForText2Image.from_pretrained(
        base_model_id, torch_dtype=dtype, variant="fp16" if dtype == torch.float16 else None,
        safety_checker=None, requires_safety_checker=False,
    )
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    inject_unet_lora(pipe.unet, rank=rank, alpha=alpha)
    load_lora_state_dict(pipe.unet, ema_lora_sd)
    pipe = pipe.to(device)
    pipe.unet.eval()

    mp = json.loads(Path(mp_json_path).read_text())
    prompts, slugs = [], []
    for pair in mp["pairs"]:
        for side in ("a", "b"):
            prompts.append(pair[side]["prompt"])
            slugs.append(pair[side]["slug"])

    plans = []
    with torch.inference_mode():
        for p in prompts:
            gen = torch.Generator(device=device).manual_seed(2026)
            im = pipe(prompt=p, num_inference_steps=4, guidance_scale=0.0, height=res, width=res, generator=gen).images[0]
            plans.append(im)

    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Vectorize with soft-blended pure-brushstroke differentiable optimizer!
    dcfg = DiffVectorizerConfig()
    docs = [vectorize_image_diff(np.asarray(im, dtype=np.float32) / 255.0, device=device, cfg=dcfg)[0] for im in plans]
    with tempfile.TemporaryDirectory() as td:
        paints = render_docs_native(docs, svg2drawing_js, td, size=384)

    psnrs = []
    for pl, pt in zip(plans, paints):
        a = np.asarray(pl.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        b = np.asarray(pt.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        psnrs.append(float(-10.0 * math.log10(float(np.mean((a - b) ** 2)) + 1e-12)))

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
    sheet.save(out_jpg, format="JPEG", quality=86, optimize=True)
    return round(float(np.mean(psnrs)), 2), round(float(np.median(psnrs)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model", default="stabilityai/sd-turbo")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--spatial-upsample", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        is_volta = torch.cuda.get_device_capability(local_rank)[0] < 8
        if is_volta:
            torch.backends.cudnn.enabled = False
        amp_dtype = torch.float16 if is_volta else torch.bfloat16
    else:
        device = torch.device("cpu")
        is_volta = False
        amp_dtype = torch.float32

    if world_size > 1:
        dist.init_process_group(backend="gloo" if is_volta else "nccl")
    is_main = local_rank == 0

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    split_map = {str(r): sp for r, sp in zip(stbl["id"].to_pylist(), stbl["split"].to_pylist())}
    idx_tbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx = {str(r): (int(o), int(l)) for r, o, l in zip(idx_tbl["id"].to_pylist(), idx_tbl["offset"].to_pylist(), idx_tbl["length"].to_pylist())}

    train_rows, val_rows = [], []
    n_sp = 0
    pf = pq.ParquetFile(args.train_parquet)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["id", "caption_short", "caption_medium", "caption_detailed"])
        for rid, cs, cm, cd in zip(
            tbl["id"].to_pylist(), tbl["caption_short"].to_pylist(),
            tbl["caption_medium"].to_pylist(), tbl["caption_detailed"].to_pylist(),
        ):
            srid = str(rid)
            if srid not in img_idx or srid not in split_map:
                continue
            cs, cm, cd = cs or "", cm or "", cd or ""
            is_sp = bool(SPATIAL_RE.search(cd) or SPATIAL_RE.search(cm))
            row = (srid, cs, cm, cd, is_sp)
            if split_map[srid] == "train":
                train_rows.append(row)
                if is_sp:
                    n_sp += 1
                    for _ in range(max(0, args.spatial_upsample - 1)):
                        train_rows.append(row)
            else:
                val_rows.append(row)

    if is_main:
        print(f"Dataset ready: train_rows={len(train_rows)} (spatial={n_sp} x{args.spatial_upsample}), val_rows={len(val_rows)}", flush=True)

    train_ds = TurboPaintingDataset(train_rows, args.img_bin, img_idx, res=args.res, augment=True)
    val_ds = TurboPaintingDataset(val_rows[:512], args.img_bin, img_idx, res=args.res, augment=False)
    sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    pipe = AutoPipelineForText2Image.from_pretrained(
        args.base_model, torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False,
    )
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder.to(device=device, dtype=amp_dtype).eval()
    vae = pipe.vae.to(device=device, dtype=amp_dtype).eval()
    unet = pipe.unet.to(device=device, dtype=torch.float32)
    noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    del pipe

    for p in text_encoder.parameters():
        p.requires_grad_(False)
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in unet.parameters():
        p.requires_grad_(False)

    replaced = inject_unet_lora(unet, rank=args.rank, alpha=args.alpha)
    unet = unet.to(device)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    if is_main:
        print(f"Injected SD-Turbo LoRA (r={args.rank}) into {len(replaced)} layers: {sum(p.numel() for p in trainable)/1e6:.2f}M trainable params", flush=True)

    ema_lora = get_lora_state_dict(unet)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    step = 0
    best_val = 1e9
    latest_path = out_dir / "checkpoint_latest.pt"
    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(unet, ck["lora"])
        ema_lora = ck["ema_lora"]
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        best_val = float(ck.get("best_val", 1e9))
        if is_main:
            print(f"Resumed SD-Turbo LoRA from step {step} (best_val={best_val:.4f})", flush=True)

    if world_size > 1:
        unet = DDP(unet, device_ids=[local_rank], find_unused_parameters=False)
    raw_unet = unet.module if isinstance(unet, DDP) else unet

    alphas_cumprod = noise_sched.alphas_cumprod.to(device=device, dtype=torch.float32)
    turbo_ts = torch.tensor(TURBO_TIMESTEPS, device=device, dtype=torch.long)
    scaling_factor = float(vae.config.scaling_factor)

    def lr_scale(s):
        warmup = 300
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, float(s - warmup) / float(max(1, args.steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    epoch = 0
    micro = 0
    opt.zero_grad(set_to_none=True)
    unet.train()
    t_log = time.perf_counter()
    loss_acc = 0.0
    loss_cnt = 0

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for imgs, caps in train_loader:
            if step >= args.steps:
                break
            imgs = imgs.to(device, non_blocking=True)
            input_ids = tokenizer(
                list(caps), padding="max_length", truncation=True,
                max_length=tokenizer.model_max_length, return_tensors="pt",
            ).input_ids.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                latents = vae.encode(imgs.to(amp_dtype)).latent_dist.sample().float() * scaling_factor
                enc_hidden = text_encoder(input_ids)[0]

            B = latents.shape[0]
            noise = torch.randn_like(latents)
            t_idx = torch.randint(0, len(TURBO_TIMESTEPS), (B,), device=device)
            timesteps = turbo_ts[t_idx]
            noisy = noise_sched.add_noise(latents, noise, timesteps)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred_eps = unet(noisy.to(amp_dtype), timesteps, encoder_hidden_states=enc_hidden).sample.float()
                loss_eps = F.mse_loss(pred_eps, noise)
                # Direct predicted-x0 L1 loss keeps 4-step turbo outputs crisp & painterly
                a_t = alphas_cumprod[timesteps].view(B, 1, 1, 1)
                pred_x0 = (noisy - torch.sqrt(1.0 - a_t) * pred_eps) / torch.sqrt(a_t).clamp_min(1e-3)
                loss_x0 = F.l1_loss(pred_x0.clamp(-6.0, 6.0), latents.clamp(-6.0, 6.0))
                loss = (loss_eps + 0.15 * loss_x0) / float(args.grad_accum)

            scaler.scale(loss).backward()
            loss_acc += float(loss.item() * args.grad_accum)
            loss_cnt += 1
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            cur_lr = args.lr * lr_scale(step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            if is_main:
                decay = min(0.999, (1.0 + step) / (10.0 + step))
                cur_lora = get_lora_state_dict(raw_unet)
                for k in ema_lora:
                    ema_lora[k].mul_(decay).add_(cur_lora[k], alpha=1.0 - decay)

            if is_main and (step % 100 == 0 or step == 1):
                dt = time.perf_counter() - t_log
                sps = (100.0 if step > 1 else 1.0) / max(1e-3, dt)
                print(f"step {step}/{args.steps} | loss={loss_acc / max(1, loss_cnt):.4f} | lr={cur_lr:.2e} | {sps:.2f} step/s", flush=True)
                t_log = time.perf_counter()
                loss_acc = 0.0
                loss_cnt = 0

            if is_main and (step % 500 == 0):
                atomic_save(
                    {"step": step, "best_val": best_val, "rank": args.rank, "alpha": args.alpha,
                     "lora": get_lora_state_dict(raw_unet), "ema_lora": ema_lora, "opt": opt.state_dict()},
                    latest_path,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    saved_l = get_lora_state_dict(raw_unet)
                    load_lora_state_dict(raw_unet, ema_lora)
                    raw_unet.eval()
                    v_losses = []
                    with torch.inference_mode():
                        for v_imgs, v_caps in val_loader:
                            v_imgs = v_imgs.to(device, non_blocking=True)
                            v_ids = tokenizer(list(v_caps), padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(device)
                            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                vl = vae.encode(v_imgs.to(amp_dtype)).latent_dist.mean.float() * scaling_factor
                                vh = text_encoder(v_ids)[0]
                                vb = vl.shape[0]
                                vt = turbo_ts[torch.arange(vb, device=device) % len(TURBO_TIMESTEPS)]
                                vn = torch.randn_like(vl)
                                vp = raw_unet(noise_sched.add_noise(vl, vn, vt).to(amp_dtype), vt, encoder_hidden_states=vh).sample.float()
                                v_losses.append(float(F.mse_loss(vp, vn).item()))
                    val_loss = float(np.mean(v_losses))
                    load_lora_state_dict(raw_unet, saved_l)
                    raw_unet.train()

                    p_mean, p_med = evaluate_minimal_pairs_v3(
                        args.base_model, ema_lora, args.rank, args.alpha,
                        args.minimal_pairs, args.svg2drawing,
                        out_dir / f"val_v3_step{step:06d}.jpg",
                        device, amp_dtype, res=args.res,
                    )
                    print(f"step {step}/{args.steps} | VAL turbo_mse={val_loss:.4f} | diffvec_psnr={p_mean:.2f}/{p_med:.2f} dB", flush=True)
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, "val_turbo_mse": round(val_loss, 5), "diffvec_psnr_mean": p_mean, "diffvec_psnr_median": p_med}, indent=2))
                    if val_loss < best_val:
                        best_val = val_loss
                        atomic_save({"step": step, "val_loss": val_loss, "rank": args.rank, "alpha": args.alpha, "ema_lora": ema_lora}, out_dir / "lora_best.pt")
                        export_merged_unet_sdturbo(args.base_model, ema_lora, args.rank, args.alpha, out_dir / "unet_merged_best")
                        print(f"step {step}/{args.steps} | Exported new best merged SD-Turbo UNet -> {out_dir / 'unet_merged_best'}", flush=True)
                if world_size > 1:
                    dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
