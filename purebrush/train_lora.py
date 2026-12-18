"""
PureBrush Stage-1 Trainer: Painterly + Spatial-Grounded LoRA Fine-Tuning of BK-SDM-Tiny (~447.7M total).

Trains rank-64 LoRA adapters (pure PyTorch, zero peft dependency) on all attention & FFN projections
of nota-ai/bk-sdm-tiny's 323M UNet at 384x384 (48x48 latent):
  - Preserves open-world rare nouns (robin, tulip, gondola, fox, owl, teapot) via LoRA regularization
  - Teaches cohesive painterly style natively for high-fidelity Stage-2 vectorization
  - Fixes left/right spatial obedience via 4x spatial-caption upsampling + synchronized horizontal flip
  - Strips verbose "The painting features/depicts..." boilerplate 60% of the time for concise prompt support
  - Uses Min-SNR-gamma (gamma=5.0) + noise offset (0.05) + EMA (0.999)
  - Exports a standard merged diffusers UNet2DConditionModel (`purebrush-unet/`) with ZERO extra
    inference params (447.7M total with TAESD 1.2M + CLIP 123M + UNet 323M + 0-param Stage-2 vectorizer).

Preemption-safe: atomic checkpoint_latest.pt + auto-resume. Supports single-GPU or torchrun DDP.
"""
import argparse
import copy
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
from diffusers import AutoencoderTiny, DDPMScheduler, DPMSolverMultistepScheduler, StableDiffusionPipeline

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from purebrush.plan_vectorizer import VectorizerConfig, vectorize_image  # noqa: E402


def swap_left_right_text(text: str) -> str:
    """Swap left/right directional tokens in captions during horizontal flip augmentation."""
    def _repl(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        rep = "right" if low == "left" else "left"
        if tok.isupper():
            return rep.upper()
        if tok[0].isupper():
            return rep.capitalize()
        return rep

    return re.sub(r"\b(left|right)\b", _repl, text, flags=re.IGNORECASE)


BOILERPLATE_RE = re.compile(
    r"^(?:the|this)\s+(?:painting|artwork|image|piece|illustration|scene)\s+"
    r"(?:depicts|features|showcases|shows|presents|captures|portrays|displays|employs|is\s+a)\s+",
    re.IGNORECASE,
)
SPATIAL_RE = re.compile(r"\b(?:left|right)\b", re.IGNORECASE)


def clean_caption(cap: str, strip_prob: float, rng: np.random.Generator) -> str:
    if not cap:
        return ""
    s = cap.strip()
    if float(rng.random()) < strip_prob:
        s2 = BOILERPLATE_RE.sub("", s).strip()
        if len(s2) >= 8:
            s = s2[0].upper() + s2[1:]
    return s


class LoRALinear(nn.Module):
    """Drop-in rank-r LoRA wrapper around nn.Linear with exact merge_to_linear()."""

    def __init__(self, base: nn.Linear, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_weight(self):
        delta = (self.lora_b @ self.lora_a) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


TARGET_SUFFIXES = (".to_q", ".to_k", ".to_v", ".to_out.0", ".proj_in", ".proj_out", ".ff.net.0.proj", ".ff.net.2")


def inject_unet_lora(unet: nn.Module, rank: int = 64, alpha: float = 64.0) -> list:
    replaced = []
    for name, mod in list(unet.named_modules()):
        if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in TARGET_SUFFIXES):
            parent_name, attr = name.rsplit(".", 1)
            parent = unet.get_submodule(parent_name)
            setattr(parent, attr, LoRALinear(mod, rank=rank, alpha=alpha))
            replaced.append(name)
    return replaced


def get_lora_state_dict(unet: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in unet.state_dict().items() if "lora_a" in k or "lora_b" in k}


def load_lora_state_dict(unet: nn.Module, sd: dict) -> None:
    cur = unet.state_dict()
    for k, v in sd.items():
        if k in cur:
            cur[k].copy_(v.to(cur[k].device, dtype=cur[k].dtype))


@torch.no_grad()
def export_merged_unet(base_model_id: str, lora_sd: dict, rank: int, alpha: float, out_dir: Path) -> None:
    """Fold LoRA weights into a clean vanilla diffusers UNet2DConditionModel (0 extra inference params)."""
    from diffusers import UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet", torch_dtype=torch.float16)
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
        import shutil
        shutil.rmtree(tmp_dir)
    unet.save_pretrained(str(tmp_dir))
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    os.replace(str(tmp_dir), str(out_dir))


class PaintingCaptionDataset(Dataset):
    def __init__(self, rows, img_bin, img_idx_map, res=384, augment=True, cfg_drop=0.10):
        self.rows = rows
        self.img_bin = img_bin
        self.img_idx_map = img_idx_map
        self.res = res
        self.augment = augment
        self.cfg_drop = cfg_drop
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
            if float(rng.random()) < self.cfg_drop:
                cap = ""
                do_flip = bool(rng.random() < 0.5)
            else:
                if is_spatial and float(rng.random()) < 0.80:
                    cap = cd or cm or cs
                else:
                    u = float(rng.random())
                    cap = cs if u < 0.20 else (cm if u < 0.50 else cd)
                cap = clean_caption(cap, strip_prob=0.60, rng=rng)
                do_flip = bool(rng.random() < 0.5)
                if do_flip:
                    cap = swap_left_right_text(cap)
            if do_flip:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        else:
            cap = clean_caption(cm or cd or cs, strip_prob=0.50, rng=rng)

        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        img_t = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        return img_t, cap


def render_docs_native(docs, svg2drawing_js, tmp_dir, size=256):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_js), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    imgs = []
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"v_{i:04d}.png")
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


@torch.inference_mode()
def evaluate_minimal_pairs(
    base_model_id, ema_lora_sd, rank, alpha, mp_json_path, svg2drawing_js, out_jpg, device, dtype, res=384, steps=12, cfg=7.5
):
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_id, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    )
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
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
    for p in prompts:
        gen = torch.Generator(device=device).manual_seed(2026)
        im = pipe(prompt=p, num_inference_steps=steps, guidance_scale=cfg, height=res, width=res, generator=gen).images[0]
        plans.append(im.resize((256, 256), Image.Resampling.LANCZOS))

    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()

    vec_cfg = VectorizerConfig(target_strokes=512)
    docs = [vectorize_image(np.asarray(im, dtype=np.float32) / 255.0, vec_cfg)[0] for im in plans]
    with tempfile.TemporaryDirectory() as td:
        paints = render_docs_native(docs, svg2drawing_js, td, size=256)

    psnrs = []
    for pl, pt in zip(plans, paints):
        a = np.asarray(pl, dtype=np.float32) / 255.0
        b = np.asarray(pt, dtype=np.float32) / 255.0
        psnrs.append(float(-10.0 * math.log10(float(np.mean((a - b) ** 2)) + 1e-12)))

    # 12 rows x 4 cols: [Plan A | Paint A | Plan B | Paint B]
    tile, pad, lbl_h = 160, 6, 20
    n_pairs = len(mp["pairs"])
    sheet = Image.new("RGB", (4 * tile + 5 * pad, n_pairs * (tile + lbl_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for pi in range(n_pairs):
        ia, ib = 2 * pi, 2 * pi + 1
        y0 = pad + pi * (tile + lbl_h + pad)
        for ci, (im, lbl) in enumerate([
            (plans[ia], f"Plan: {slugs[ia][:18]}"),
            (paints[ia], f"Paint: {slugs[ia][:17]}"),
            (plans[ib], f"Plan: {slugs[ib][:18]}"),
            (paints[ib], f"Paint: {slugs[ib][:17]}"),
        ]):
            x0 = pad + ci * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + lbl_h))
            draw.text((x0 + 4, y0 + 3), lbl, fill=(235, 235, 240))
    sheet.save(out_jpg, format="JPEG", quality=85, optimize=True)
    return round(float(np.mean(psnrs)), 2)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model", default="nota-ai/bk-sdm-tiny")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--spatial-upsample", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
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

    # Load dHash split & image index
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    split_map = {str(r): sp for r, sp in zip(stbl["id"].to_pylist(), stbl["split"].to_pylist())}
    idx_tbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx = {str(r): (int(o), int(l)) for r, o, l in zip(idx_tbl["id"].to_pylist(), idx_tbl["offset"].to_pylist(), idx_tbl["length"].to_pylist())}

    train_rows, val_rows = [], []
    n_spatial_raw = 0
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
                    n_spatial_raw += 1
                    for _ in range(max(0, args.spatial_upsample - 1)):
                        train_rows.append(row)
            else:
                val_rows.append(row)

    if is_main:
        print(f"Dataset ready: train_rows={len(train_rows)} (spatial_raw={n_spatial_raw}, x{args.spatial_upsample}), val_rows={len(val_rows)}", flush=True)

    train_ds = PaintingCaptionDataset(train_rows, args.img_bin, img_idx, res=args.res, augment=True)
    val_ds = PaintingCaptionDataset(val_rows[:1024], args.img_bin, img_idx, res=args.res, augment=False)
    sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Load frozen CLIP text encoder + frozen SD VAE + BK-SDM-Tiny UNet with LoRA
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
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
        print(f"Injected LoRA (r={args.rank}, alpha={args.alpha}) into {len(replaced)} linear layers: {sum(p.numel() for p in trainable)/1e6:.2f}M trainable params", flush=True)

    ema_lora = get_lora_state_dict(unet)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.999))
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
            print(f"Resumed from step {step} (best_val={best_val:.4f})", flush=True)

    if world_size > 1:
        unet = DDP(unet, device_ids=[local_rank], find_unused_parameters=False)
    raw_unet = unet.module if isinstance(unet, DDP) else unet

    # Precompute Min-SNR-gamma weights (gamma=5.0)
    alphas_cumprod = noise_sched.alphas_cumprod.to(device=device, dtype=torch.float32)
    snr = alphas_cumprod / (1.0 - alphas_cumprod).clamp(min=1e-6)
    min_snr_weights = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp(min=1e-6)

    def lr_scale(s):
        warmup = 500
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = min(1.0, float(s - warmup) / float(max(1, args.steps - warmup)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scaling_factor = float(vae.config.scaling_factor)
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
            tok_out = tokenizer(
                list(caps), padding="max_length", truncation=True,
                max_length=tokenizer.model_max_length, return_tensors="pt",
            )
            input_ids = tok_out.input_ids.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                latents = vae.encode(imgs.to(amp_dtype)).latent_dist.sample().float() * scaling_factor
                enc_hidden = text_encoder(input_ids)[0]

            B = latents.shape[0]
            noise = torch.randn_like(latents)
            noise = noise + 0.05 * torch.randn((B, latents.shape[1], 1, 1), device=device)
            timesteps = torch.randint(0, noise_sched.config.num_train_timesteps, (B,), device=device, dtype=torch.long)
            noisy = noise_sched.add_noise(latents, noise, timesteps)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = unet(noisy.to(amp_dtype), timesteps, encoder_hidden_states=enc_hidden).sample.float()
                per_ex_mse = ((pred - noise) ** 2).mean(dim=(1, 2, 3))
                w = min_snr_weights[timesteps]
                loss = (per_ex_mse * w).mean() / float(args.grad_accum)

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

            # Update EMA LoRA
            if is_main:
                decay = min(0.999, (1.0 + step) / (10.0 + step))
                cur_lora = get_lora_state_dict(raw_unet)
                for k in ema_lora:
                    ema_lora[k].mul_(decay).add_(cur_lora[k], alpha=1.0 - decay)

            if is_main and (step % 100 == 0 or step == 1):
                dt = time.perf_counter() - t_log
                sps = (100.0 if step > 1 else 1.0) / max(1e-3, dt)
                avg_l = loss_acc / max(1, loss_cnt)
                print(f"step {step}/{args.steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | {sps:.2f} step/s", flush=True)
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
                    # Validation loss with EMA LoRA
                    saved_train_lora = get_lora_state_dict(raw_unet)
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
                                vt = torch.linspace(50, 950, vb, device=device).long()
                                vn = torch.randn_like(vl)
                                vnoisy = noise_sched.add_noise(vl, vn, vt)
                                vp = raw_unet(vnoisy.to(amp_dtype), vt, encoder_hidden_states=vh).sample.float()
                                v_losses.append(float((((vp - vn) ** 2).mean(dim=(1, 2, 3)) * min_snr_weights[vt]).mean().item()))
                    val_loss = float(np.mean(v_losses))
                    load_lora_state_dict(raw_unet, saved_train_lora)
                    raw_unet.train()

                    p2p_psnr = evaluate_minimal_pairs(
                        args.base_model, ema_lora, args.rank, args.alpha,
                        args.minimal_pairs, args.svg2drawing,
                        out_dir / f"val_step{step:06d}.jpg",
                        device, amp_dtype, res=args.res, steps=12, cfg=7.5,
                    )
                    print(f"step {step}/{args.steps} | VAL min_snr_mse={val_loss:.4f} | plan2paint_psnr={p2p_psnr:.2f} dB", flush=True)
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, "val_min_snr_mse": round(val_loss, 5), "plan2paint_psnr": p2p_psnr}, indent=2))

                    if val_loss < best_val:
                        best_val = val_loss
                        atomic_save({"step": step, "val_loss": val_loss, "rank": args.rank, "alpha": args.alpha, "ema_lora": ema_lora}, out_dir / "lora_best.pt")
                        export_merged_unet(args.base_model, ema_lora, args.rank, args.alpha, out_dir / "purebrush-unet")
                        print(f"step {step}/{args.steps} | Exported new best merged UNet -> {out_dir / 'purebrush-unet'}", flush=True)

                if world_size > 1:
                    dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
