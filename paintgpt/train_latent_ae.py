"""
Train Standalone From-Scratch Continuous Latent Autoencoder (256x256 -> 32x32xC, C=8 or 16)
on the persistent dHash-deduped training split of orig_img256.bin.

Preemption-safe (requeue): atomic checkpoint_latest.pt + auto-resume.
Outputs compact <2MB JPEG contact sheets with 4x zoomed focal crops on held-out val paintings.
"""
import argparse
import io
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFile
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.latent_ae import LatentAE, LatentAEConfig, MultiScaleEdgeLoss, ae_loss  # noqa: E402
from paintgpt.tokenizer import apply_image_augmentation  # noqa: E402


class Img256SplitDataset(Dataset):
    """Zero-RAM fork-safe dataset over orig_img256.bin filtered by dhash_split_v1.parquet."""

    def __init__(self, bin_path, idx_parquet, split_parquet, split="train", augment=True):
        self.bin_path = str(bin_path)
        self.augment = augment

        stbl = pq.read_table(split_parquet, columns=["id", "split"])
        keep_ids = {
            str(rid)
            for rid, sp in zip(stbl.column("id").to_pylist(), stbl.column("split").to_pylist())
            if sp == split
        }

        itbl = pq.read_table(idx_parquet, columns=["id", "offset", "length"])
        self.items = []
        for rid, off, length in zip(
            itbl.column("id").to_pylist(),
            itbl.column("offset").to_pylist(),
            itbl.column("length").to_pylist(),
        ):
            rid_s = str(rid)
            if rid_s in keep_ids:
                self.items.append((rid_s, int(off), int(length)))
        self._fd = None
        self._pid = None

    def _get_fd(self):
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
            self._pid = pid
        return self._fd

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, off, length = self.items[idx]
        raw = os.pread(self._get_fd(), length, off)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.Resampling.LANCZOS)
        if self.augment:
            rng = np.random.default_rng()
            aug = {
                "do_flip": bool(rng.random() < 0.5),
                "do_col": bool(rng.random() < 0.35),
                "dh": float(rng.uniform(-0.025, 0.025)),
                "ds": float(rng.uniform(0.90, 1.10)),
                "dv": float(rng.uniform(0.92, 1.08)),
            }
            im = apply_image_augmentation(im, aug)
        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def tensor_to_pil(t):
    arr = ((t.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().numpy()
    return Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")


def save_ae_contact_sheet(orig_batch, recon_batch, out_path, n_show=8):
    """Save compact <2MB JPEG: for each painting, [Original | AE Recon | 4x Focal Crop Orig | 4x Focal Crop Recon]."""
    n = min(n_show, orig_batch.shape[0])
    tile = 256
    pad = 8
    cols = 4
    w = cols * tile + (cols + 1) * pad
    h = n * tile + (n + 1) * pad + 28
    sheet = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(sheet)
    headers = ["Original (256)", "AE Recon (256)", "4x Edge Crop (Orig)", "4x Edge Crop (Recon)"]
    for ci, title in enumerate(headers):
        draw.text((pad + ci * (tile + pad) + 8, 6), title, fill=(235, 235, 240))

    for i in range(n):
        im_o = tensor_to_pil(orig_batch[i])
        im_r = tensor_to_pil(recon_batch[i])

        # Automatically locate highest-gradient 64x64 focal region for 4x zoom comparison
        gray = np.asarray(im_o.convert("L"), dtype=np.float32)
        gx = np.abs(gray[:, 1:] - gray[:, :-1])
        gy = np.abs(gray[1:, :] - gray[:-1, :])
        grad = gx[:-1, :] + gy[:, :-1]
        best_score, bx, by = -1.0, 96, 96
        for cy in range(16, 192, 16):
            for cx in range(16, 192, 16):
                sc = float(grad[cy : cy + 64, cx : cx + 64].mean())
                if sc > best_score:
                    best_score, bx, by = sc, cx, cy
        crop_o = im_o.crop((bx, by, bx + 64, by + 64)).resize((tile, tile), Image.Resampling.NEAREST)
        crop_r = im_r.crop((bx, by, bx + 64, by + 64)).resize((tile, tile), Image.Resampling.NEAREST)

        y0 = 28 + pad + i * (tile + pad)
        for ci, panel in enumerate((im_o, im_r, crop_o, crop_r)):
            sheet.paste(panel, (pad + ci * (tile + pad), y0))

    sheet.save(out_path, format="JPEG", quality=88, optimize=True)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def evaluate_ae(model, val_loader, edge_fn, device, amp_dtype, max_batches=32):
    model.eval()
    psnrs, l1s, edges = [], [], []
    z_sum, z_sq_sum, z_cnt = 0.0, 0.0, 0
    vis_o, vis_r = None, None
    for bi, x in enumerate(val_loader):
        if bi >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            recon, mean, _ = model(x, sample=False)
        x_f, r_f = x.float(), recon.float()
        mse_per = ((x_f - r_f) * 0.5).pow(2).mean(dim=(1, 2, 3))
        psnr_b = -10.0 * torch.log10(mse_per + 1e-12)
        psnrs.extend(psnr_b.cpu().tolist())
        l1s.append(float(F.l1_loss(r_f, x_f).item()))
        edges.append(float(edge_fn(r_f, x_f).item()))
        mf = mean.float()
        z_sum += float(mf.sum().item())
        z_sq_sum += float(mf.pow(2).sum().item())
        z_cnt += mf.numel()
        if vis_o is None:
            vis_o, vis_r = x[:8].cpu(), recon[:8].cpu()
    z_mean = z_sum / max(1, z_cnt)
    z_std = math.sqrt(max(1e-8, z_sq_sum / max(1, z_cnt) - z_mean * z_mean))
    return {
        "val_psnr": float(np.mean(psnrs)),
        "val_psnr_p10": float(np.quantile(psnrs, 0.10)),
        "val_l1": float(np.mean(l1s)),
        "val_edge": float(np.mean(edges)),
        "latent_mean": z_mean,
        "latent_std": z_std,
    }, vis_o, vis_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--latent-ch", type=int, default=8)
    ap.add_argument("--kl-weight", type=float, default=1e-6)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    is_volta = (torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] < 8)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    if is_volta:
        torch.backends.cudnn.enabled = False
    if ddp:
        dist.init_process_group(backend="gloo" if is_volta else "nccl")

    torch.manual_seed(args.seed + rank)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = Img256SplitDataset(args.img_bin, args.img_idx, args.split_parquet, split="train", augment=True)
    val_ds = Img256SplitDataset(args.img_bin, args.img_idx, args.split_parquet, split="val", augment=False)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    cfg = LatentAEConfig(latent_ch=args.latent_ch, kl_weight=args.kl_weight)
    model = LatentAE(cfg).to(device)
    edge_fn = MultiScaleEdgeLoss().to(device)

    if rank == 0:
        enc_m = sum(p.numel() for p in model.encoder.parameters()) / 1e6
        dec_m = sum(p.numel() for p in model.decoder.parameters()) / 1e6
        print(
            f"LatentAE (C={args.latent_ch}) | train={len(train_ds):,} val={len(val_ds):,} "
            f"| enc={enc_m:.2f}M dec={dec_m:.2f}M | world={world_size}",
            flush=True,
        )

    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-4)
    use_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    step = 0
    best_psnr = -1.0
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        best_psnr = float(ck.get("best_psnr", -1.0))
        if rank == 0:
            print(f"Resumed LatentAE from step {step} (best_psnr={best_psnr:.2f} dB)", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * float(s + 1) / float(max(1, args.warmup))
        prog = float(s - args.warmup) / float(max(1, args.steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    t0 = time.perf_counter()
    epoch = 0
    model.train()
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for x in train_loader:
            if step >= args.steps:
                break
            lr = lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr

            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                recon, mean, logvar = model(x, sample=True)
                loss, parts = ae_loss(recon, x, mean, logvar, edge_fn, kl_weight=args.kl_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

            if rank == 0 and (step % 100 == 0 or step == 1):
                dt = time.perf_counter() - t0
                print(
                    f"step {step}/{args.steps} | loss={loss.item():.4f} l1={parts['l1']:.4f} "
                    f"edge={parts['edge']:.4f} lr={lr:.2e} | {dt:.0f}s",
                    flush=True,
                )

            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                atomic_save(
                    {
                        "cfg": asdict(cfg),
                        "model": raw_model.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "best_psnr": best_psnr,
                    },
                    ckpt_latest,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if rank == 0:
                    metrics, vis_o, vis_r = evaluate_ae(raw_model, val_loader, edge_fn, device, amp_dtype)
                    print(
                        f"step {step}/{args.steps} | VAL psnr={metrics['val_psnr']:.2f}dB "
                        f"(p10={metrics['val_psnr_p10']:.2f}dB) l1={metrics['val_l1']:.4f} "
                        f"edge={metrics['val_edge']:.4f} z_std={metrics['latent_std']:.3f}",
                        flush=True,
                    )
                    save_ae_contact_sheet(vis_o, vis_r, out_dir / f"val_recon_step{step:06d}.jpg")
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, **metrics}, indent=2))
                    if metrics["val_psnr"] > best_psnr:
                        best_psnr = metrics["val_psnr"]
                        atomic_save(
                            {
                                "cfg": asdict(cfg),
                                "model": raw_model.state_dict(),
                                "decoder": raw_model.decoder.state_dict(),
                                "step": step,
                                "metrics": metrics,
                            },
                            out_dir / "checkpoint_best.pt",
                        )
                    model.train()
                if ddp:
                    dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
