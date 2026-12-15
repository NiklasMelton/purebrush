"""
Stage-1 Visual Planner Trainer: Jointly fine-tune Text Encoder T (~14M) + Rectified-Flow DiT P (~65M)
over frozen LatentAE (32x32xC) on the persistent dHash-deduped training split.

Features:
  - Logit-normal timestep sampling (SD3/Flux) for crisp small focal details
  - 10% unconditional CFG text dropout + synchronized horizontal flip + swap_left_right_text
  - EMA weights for P + periodic Gate G1 evaluation on all 12 unseen minimal pairs (24 prompts)
  - Volta-safe DDP (gloo + cudnn off on SM<80, nccl + bf16 on SM>=80)
  - Preemption-safe (requeue): atomic checkpoint_latest.pt + auto-resume
"""
import argparse
import copy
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
from tokenizers import Tokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.latent_ae import LatentAE, LatentAEConfig  # noqa: E402
from paintgpt.planner_dit import PlannerDiT, PlannerDiTConfig  # noqa: E402
from paintgpt.text_encoder import PaintGPTTextEncoder, TextEncoderConfig  # noqa: E402
from paintgpt.tokenizer import apply_image_augmentation, swap_left_right_text  # noqa: E402
from paintgpt.train_text_encoder import encode_text_bpe  # noqa: E402


class PlannerDataset(Dataset):
    def __init__(self, rows, img_bin, img_idx_map, tok, max_len=96, augment=True, cfg_drop=0.10):
        self.rows = rows
        self.img_bin = str(img_bin)
        self.img_idx_map = img_idx_map
        self.tok = tok
        self.max_len = max_len
        self.augment = augment
        self.cfg_drop = cfg_drop
        self._fd = None
        self._pid = None

    def _get_fd(self):
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            self._fd = os.open(self.img_bin, os.O_RDONLY)
            self._pid = pid
        return self._fd

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rid, cs, cm, cd = self.rows[idx]
        off, length = self.img_idx_map[rid]
        raw = os.pread(self._get_fd(), length, off)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.Resampling.LANCZOS)

        if self.augment:
            rng = np.random.default_rng()
            if float(rng.random()) < self.cfg_drop:
                cap = ""
                do_flip = bool(rng.random() < 0.5)
            else:
                u = float(rng.random())
                cap = cs if u < 0.30 else (cm if u < 0.65 else cd)
                do_flip = bool(rng.random() < 0.5)
                if do_flip:
                    cap = swap_left_right_text(cap)
            if do_flip:
                im = apply_image_augmentation(im, {"do_flip": True, "do_col": False, "dh": 0.0, "ds": 1.0, "dv": 1.0})
        else:
            cap = cm

        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        img_t = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        ids, mask = encode_text_bpe(self.tok, cap, max_len=self.max_len)
        return img_t, torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


def tensor_to_pil(t):
    arr = ((t.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().numpy()
    return Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")


@torch.inference_mode()
def render_g1_minimal_pairs(
    ema_planner,
    text_enc,
    ae_dec,
    tok,
    mp_json_path,
    latent_mean,
    latent_std,
    out_jpg,
    device,
    amp_dtype,
    max_len=96,
    flow_steps=20,
    cfg_scale=4.5,
):
    """Generate all 12 minimal pairs (24 prompts) with fixed matched noise seeds per pair -> <2MB JPEG."""
    ema_planner.eval()
    text_enc.eval()
    ae_dec.eval()

    mp = json.loads(Path(mp_json_path).read_text())
    pairs = mp["pairs"]

    prompts_a = [p["a"]["prompt"] for p in pairs]
    prompts_b = [p["b"]["prompt"] for p in pairs]
    all_prompts = prompts_a + prompts_b + [""] * len(pairs)

    ids_l, mask_l = [], []
    for p in all_prompts:
        ids, m = encode_text_bpe(tok, p, max_len=max_len)
        ids_l.append(ids)
        mask_l.append(m)
    ids_t = torch.tensor(ids_l, dtype=torch.long, device=device)
    mask_t = torch.tensor(mask_l, dtype=torch.bool, device=device)

    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        seq_all, pool_all = text_enc(ids_t, mask_t)

    n = len(pairs)
    seq_a, pool_a, m_a = seq_all[:n], pool_all[:n], mask_t[:n]
    seq_b, pool_b, m_b = seq_all[n : 2 * n], pool_all[n : 2 * n], mask_t[n : 2 * n]
    seq_u, pool_u, m_u = seq_all[2 * n :], pool_all[2 * n :], mask_t[2 * n :]

    # Matched initial noise between pair A and pair B isolates prompt-conditioned differences!
    gen_a = torch.Generator(device=device).manual_seed(2026)
    gen_b = torch.Generator(device=device).manual_seed(2026)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        z_a = ema_planner.sample_euler(seq_a, pool_a, m_a, seq_u, pool_u, m_u, steps=flow_steps, cfg_scale=cfg_scale, generator=gen_a)
        z_b = ema_planner.sample_euler(seq_b, pool_b, m_b, seq_u, pool_u, m_u, steps=flow_steps, cfg_scale=cfg_scale, generator=gen_b)
        img_a = ae_dec((z_a * latent_std + latent_mean).to(amp_dtype))
        img_b = ae_dec((z_b * latent_std + latent_mean).to(amp_dtype))

    # Build 6 rows x 4 cols (2 pairs per row, each pair side-by-side [A | B])
    tile = 224
    pad = 8
    lbl_h = 26
    rows_n = (n + 1) // 2
    w = 4 * tile + 5 * pad
    h = rows_n * (tile + lbl_h + pad) + pad
    sheet = Image.new("RGB", (w, h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    for idx, pair in enumerate(pairs):
        r = idx // 2
        c = (idx % 2) * 2
        y0 = pad + r * (tile + lbl_h + pad)
        xa = pad + c * (tile + pad)
        xb = pad + (c + 1) * (tile + pad)
        ia = tensor_to_pil(img_a[idx]).resize((tile, tile), Image.Resampling.LANCZOS)
        ib = tensor_to_pil(img_b[idx]).resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(ia, (xa, y0 + lbl_h))
        sheet.paste(ib, (xb, y0 + lbl_h))
        draw.text((xa + 4, y0 + 5), f"{pair['a']['slug'][:28]}", fill=(230, 235, 245))
        draw.text((xb + 4, y0 + 5), f"{pair['b']['slug'][:28]}", fill=(245, 230, 210))

    sheet.save(out_jpg, format="JPEG", quality=86, optimize=True)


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
    ap.add_argument("--ae-ckpt", required=True)
    ap.add_argument("--text-ckpt", required=True)
    ap.add_argument("--bpe-path", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--text-lr-mult", type=float, default=0.15)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=3)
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

    # Load frozen LatentAE + latent normalization stats
    ae_ck = torch.load(args.ae_ckpt, map_location="cpu", weights_only=False)
    ae_cfg = LatentAEConfig(**ae_ck["cfg"])
    ae = LatentAE(ae_cfg).to(device).eval()
    ae.load_state_dict(ae_ck["model"])
    for p in ae.parameters():
        p.requires_grad_(False)
    ae_metrics = ae_ck.get("metrics", {})
    latent_mean = float(ae_metrics.get("latent_mean", 0.0))
    latent_std = float(ae_metrics.get("latent_std", 1.0))

    # Load contrastively pretrained TextEncoder T
    txt_ck = torch.load(args.text_ckpt, map_location="cpu", weights_only=False)
    txt_cfg = TextEncoderConfig(**txt_ck["cfg"])
    text_enc = PaintGPTTextEncoder(txt_cfg).to(device)
    text_enc.load_state_dict(txt_ck["text_encoder"])

    # Initialize Rectified-Flow DiT Planner P
    p_cfg = PlannerDiTConfig(latent_ch=ae_cfg.latent_ch, text_dim=txt_cfg.d_model)
    planner = PlannerDiT(p_cfg).to(device)
    ema_planner = copy.deepcopy(planner).eval()
    for p in ema_planner.parameters():
        p.requires_grad_(False)

    tok = Tokenizer.from_file(args.bpe_path)

    # Load dHash split + image index
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    split_map = {str(rid): sp for rid, sp in zip(stbl.column("id").to_pylist(), stbl.column("split").to_pylist())}
    itbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx_map = {
        str(rid): (int(o), int(l))
        for rid, o, l in zip(itbl.column("id").to_pylist(), itbl.column("offset").to_pylist(), itbl.column("length").to_pylist())
    }

    train_rows, val_rows = [], []
    pf = pq.ParquetFile(args.train_parquet)
    for batch in pf.iter_batches(batch_size=8192, columns=["id", "caption_short", "caption_medium", "caption_detailed"]):
        for rid, cs, cm, cd in zip(
            batch.column("id").to_pylist(),
            batch.column("caption_short").to_pylist(),
            batch.column("caption_medium").to_pylist(),
            batch.column("caption_detailed").to_pylist(),
        ):
            rid_s = str(rid)
            if rid_s not in img_idx_map:
                continue
            sp = split_map.get(rid_s)
            row = (rid_s, cs or "", cm or "", cd or "")
            if sp == "train":
                train_rows.append(row)
            elif sp == "val":
                val_rows.append(row)

    train_ds = PlannerDataset(train_rows, args.img_bin, img_idx_map, tok, max_len=txt_cfg.max_seq_len, augment=True)
    val_ds = PlannerDataset(val_rows, args.img_bin, img_idx_map, tok, max_len=txt_cfg.max_seq_len, augment=False, cfg_drop=0.0)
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

    if rank == 0:
        p_m = sum(p.numel() for p in planner.parameters()) / 1e6
        t_m = sum(p.numel() for p in text_enc.parameters()) / 1e6
        d_m = sum(p.numel() for p in ae.decoder.parameters()) / 1e6
        print(
            f"Stage-1 Planner P={p_m:.2f}M + T={t_m:.2f}M + A.dec={d_m:.2f}M (C={ae_cfg.latent_ch}, "
            f"z_mean={latent_mean:.3f}, z_std={latent_std:.3f}) | train={len(train_ds):,} val={len(val_ds):,} "
            f"| eff_bs={args.batch_size*args.grad_accum*world_size}",
            flush=True,
        )

    raw_planner, raw_text = planner, text_enc
    if ddp:
        planner = DDP(planner, device_ids=[local_rank])
        text_enc = DDP(text_enc, device_ids=[local_rank])

    opt = torch.optim.AdamW(
        [
            {"params": planner.parameters(), "lr": args.lr},
            {"params": text_enc.parameters(), "lr": args.lr * args.text_lr_mult},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.02,
    )
    use_bf16 = (device.type == "cuda" and not is_volta and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    step = 0
    best_val = 1e9
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_planner.load_state_dict(ck["planner"])
        ema_planner.load_state_dict(ck["ema_planner"])
        raw_text.load_state_dict(ck["text_encoder"])
        opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", 1e9))
        if rank == 0:
            print(f"Resumed Planner P+T from step {step} (best_val={best_val:.4f})", flush=True)

    def lr_scale(s):
        if s < args.warmup:
            return float(s + 1) / float(max(1, args.warmup))
        prog = float(s - args.warmup) / float(max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t0 = time.perf_counter()
    epoch = 0
    micro = 0
    opt.zero_grad(set_to_none=True)
    planner.train()
    text_enc.train()

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for imgs, ids, mask in train_loader:
            if step >= args.steps:
                break
            imgs = imgs.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, z_mean, _ = ae.encode(imgs, sample=False)
                z1 = (z_mean.float() - latent_mean) / max(1e-4, latent_std)

            B = z1.shape[0]
            # Logit-normal timestep sampling in (0, 1)
            t = torch.sigmoid(torch.randn((B,), device=device, dtype=torch.float32))
            z0 = torch.randn_like(z1)
            t_view = t.view(B, 1, 1, 1)
            z_t = (1.0 - t_view) * z0 + t_view * z1
            v_target = z1 - z0

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                txt_seq, txt_pool = text_enc(ids, mask)
                v_pred = planner(z_t.to(amp_dtype), t, txt_seq, txt_pool, mask)
                loss = F.mse_loss(v_pred.float(), v_target) / float(args.grad_accum)

            scaler.scale(loss).backward()
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            sc = lr_scale(step)
            opt.param_groups[0]["lr"] = args.lr * sc
            opt.param_groups[1]["lr"] = args.lr * args.text_lr_mult * sc

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(planner.parameters()) + list(text_enc.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            # Update EMA
            ema_d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_planner.parameters(), raw_planner.parameters()):
                    p_ema.data.mul_(ema_d).add_(p_cur.data, alpha=1.0 - ema_d)

            if rank == 0 and (step % 100 == 0 or step == 1):
                print(
                    f"step {step}/{args.steps} | rf_mse={loss.item()*args.grad_accum:.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                atomic_save(
                    {
                        "planner_cfg": asdict(p_cfg),
                        "text_cfg": asdict(txt_cfg),
                        "ae_cfg": asdict(ae_cfg),
                        "latent_mean": latent_mean,
                        "latent_std": latent_std,
                        "planner": raw_planner.state_dict(),
                        "ema_planner": ema_planner.state_dict(),
                        "text_encoder": raw_text.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "best_val": best_val,
                    },
                    ckpt_latest,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if rank == 0:
                    # Compute val RF MSE
                    ema_planner.eval()
                    raw_text.eval()
                    v_losses = []
                    with torch.inference_mode():
                        for bi, (vi, vids, vmask) in enumerate(val_loader):
                            if bi >= 24:
                                break
                            vi = vi.to(device, non_blocking=True)
                            vids = vids.to(device, non_blocking=True)
                            vmask = vmask.to(device, non_blocking=True)
                            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                _, zm, _ = ae.encode(vi, sample=False)
                                vz1 = (zm.float() - latent_mean) / max(1e-4, latent_std)
                                vb = vz1.shape[0]
                                vt = torch.linspace(0.1, 0.9, vb, device=device)
                                vz0 = torch.randn_like(vz1)
                                vzt = (1.0 - vt.view(vb, 1, 1, 1)) * vz0 + vt.view(vb, 1, 1, 1) * vz1
                                ts, tp = raw_text(vids, vmask)
                                vp = ema_planner(vzt.to(amp_dtype), vt, ts, tp, vmask)
                                v_losses.append(float(F.mse_loss(vp.float(), vz1 - vz0).item()))
                    val_mse = float(np.mean(v_losses))
                    print(f"step {step}/{args.steps} | VAL rf_mse={val_mse:.4f} | Rendering Gate G1 minimal pairs...", flush=True)
                    render_g1_minimal_pairs(
                        ema_planner, raw_text, ae.decoder, tok, args.minimal_pairs,
                        latent_mean, latent_std, out_dir / f"g1_minimal_pairs_step{step:06d}.jpg",
                        device, amp_dtype, max_len=txt_cfg.max_seq_len,
                    )
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, "val_rf_mse": val_mse}, indent=2))
                    if val_mse < best_val:
                        best_val = val_mse
                        atomic_save(
                            {
                                "planner_cfg": asdict(p_cfg),
                                "text_cfg": asdict(txt_cfg),
                                "ae_cfg": asdict(ae_cfg),
                                "latent_mean": latent_mean,
                                "latent_std": latent_std,
                                "ema_planner": ema_planner.state_dict(),
                                "text_encoder": raw_text.state_dict(),
                                "step": step,
                                "val_rf_mse": val_mse,
                            },
                            out_dir / "checkpoint_best.pt",
                        )
                    planner.train()
                    text_enc.train()
                if ddp:
                    dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
