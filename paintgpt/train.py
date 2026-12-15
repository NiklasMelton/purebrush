"""
Train Dual-Mode PaintGPT (Spatial Visual Plan + Text -> Native v3 drawing.js):
  - Near-lossless tokenizer v3 (16x16x16 1-token RGB, 201x201 0.5-unit grid, 8-bucket opacity, 6-bucket pressure)
  - Joint Cross-Attention over frozen SigLIP 2 16x16 (256) spatial visual-plan patches + 64 text tokens
  - 20% image-plan dropout + 5% full unconditional CFG dropout -> single checkpoint supports BOTH
    Option 2 (Visual-Plan-to-Vector) AND pure Text-to-Vector!
  - Zero-RAM random-access orig_img256.bin store with synchronized flip + HSV augmentation
  - Streaming Parquet loading per DDP rank + activation checkpointing + Dual-Mode live sample sheets (JPEG < 1MB)
"""
import argparse
import gc
import io
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.tokenizer import (  # noqa: E402
    PAD,
    apply_image_augmentation,
    decode_tokens,
    encode_drawing,
)
from paintgpt.model import (  # noqa: E402
    PaintGPT,
    PaintGPTConfig,
    adapt_fpn_state_dict,
    interpolate_img_pos_state_dict,
)

EVAL_PROMPTS = [
    ("bw_sailboat", "Draw a sailboat on a lake."),
    ("bw_duck_pond", "Paint a mallard duck swimming under weeping willow branches on a quiet pond."),
    ("bw_lighthouse", "Paint a tall white lighthouse with a glowing lantern on a rocky cliff above dark ocean waves."),
    ("bw_cottage", "Paint a cozy wooden cottage with glowing windows and chimney smoke under a crescent moon."),
    ("wa_village", "A serene village nestled in green hills under a soft impressionist sky."),
    ("wa_sunset_harbor", "A golden sunset over calm harbor water with sailboats and warm reflections."),
    ("wa_vase_roses", "A still life oil painting of yellow and pink roses in a ceramic vase."),
    ("wa_stone_bridge", "An old stone arch bridge spanning a quiet river beneath sunlit mountains."),
]


class Img256Store:
    """Zero-RAM, fork-safe random-access reader for orig_img256.bin + orig_img256_idx.parquet."""

    def __init__(self, bin_path, idx_parquet):
        self.bin_path = str(bin_path)
        tbl = pq.read_table(idx_parquet, columns=["id", "offset", "length"])
        ids = tbl.column("id").to_pylist()
        offs = tbl.column("offset").to_pylist()
        lens = tbl.column("length").to_pylist()
        self.index = {str(rid): (int(o), int(l)) for rid, o, l in zip(ids, offs, lens)}
        self._fd = None
        self._pid = None

    def _get_fd(self):
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
            self._pid = pid
        return self._fd

    def get_pil(self, rid):
        rec = self.index.get(str(rid))
        if rec is None:
            return None
        off, length = rec
        raw = os.pread(self._get_fd(), length, off)
        return Image.open(io.BytesIO(raw)).convert("RGB")


def pil_to_siglip_tensor(pil_im, img_size=224):
    """Fast exact SigLIP 2 normalization: (x / 255.0 - 0.5) / 0.5 -> (3, img_size, img_size) float32."""
    im = pil_im.resize((img_size, img_size), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def get_siglip_vision_grid(vision_encoder):
    img_size = int(getattr(vision_encoder.config, "image_size", 224))
    patch_size = int(getattr(vision_encoder.config, "patch_size", 14))
    grid = img_size // patch_size
    return img_size, grid * grid


class PaintingDataset(Dataset):
    def __init__(
        self, rows, img_store=None, canvas_store=None, max_seq_len=6656, img_size=224,
        augment=True, img_drop=0.20, cfg_drop=0.05, detail_weight=1.0,
    ):
        self.rows = rows
        self.img_store = img_store
        self.canvas_store = canvas_store
        self.max_seq_len = max_seq_len
        self.img_size = int(img_size)
        self.augment = augment
        self.img_drop = img_drop
        self.cfg_drop = cfg_drop
        self.detail_weight = float(detail_weight)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        rng = np.random.default_rng() if self.augment else None

        has_img = self.img_store is not None
        if self.augment:
            u = float(rng.random())
            if u < self.cfg_drop:
                # Full unconditional CFG step (neither image nor text)
                cap = ""
                has_img = False
            else:
                if has_img and float(rng.random()) < self.img_drop:
                    # Dual-mode text-only step (20% dropout)
                    has_img = False
                u_cap = float(rng.random())
                if u_cap < 0.40:
                    cap = r["caption_short"]
                elif u_cap < 0.80:
                    cap = r["caption_medium"]
                else:
                    cap = r["caption_detailed"]
                    if "Foreground:" in cap and rng.random() < 0.5:
                        idx_fg = cap.index("Foreground:")
                        cap = cap[idx_fg:] + " " + cap[:idx_fg].strip()
        else:
            cap = r["caption_medium"]

        doc = json.loads(r["drawing_json"])
        toks, cap, aug_info, weights = encode_drawing(
            doc,
            max_seq_len=self.max_seq_len,
            rng=rng,
            augment=self.augment,
            caption=cap,
            allow_geom_aug=(not has_img),
            return_aug=True,
            detail_weight=self.detail_weight,
            return_weights=True,
        )

        pix = None
        fpn_pix = None
        if has_img:
            pil_im = self.img_store.get_pil(r["id"])
            if pil_im is not None:
                if self.augment:
                    pil_im = apply_image_augmentation(pil_im, aug_info)
                pix = pil_to_siglip_tensor(pil_im, img_size=self.img_size)
                if self.canvas_store is not None:
                    c_im = self.canvas_store.get_pil(r["id"])
                    if c_im is not None:
                        if self.augment:
                            c_im = apply_image_augmentation(c_im, aug_info)
                        c_pix = pil_to_siglip_tensor(c_im, img_size=self.img_size)
                    else:
                        c_pix = torch.zeros_like(pix)
                    fpn_pix = torch.cat([pix, c_pix, pix - c_pix], dim=0)
            else:
                has_img = False

        if pix is None:
            pix = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)
        if self.canvas_store is not None and fpn_pix is None:
            fpn_pix = torch.zeros((9, self.img_size, self.img_size), dtype=torch.float32)

        return toks, weights, cap, pix, (fpn_pix if fpn_pix is not None else pix), has_img


def make_collate_fn(max_seq_len=6656):
    def _collate(batch):
        toks_list, weights_list, caps, pix_list, fpn_list, has_img_list = zip(*batch)
        max_len = max(len(t) for t in toks_list)
        max_len = min(max_seq_len, ((max_len + 15) // 16) * 16)
        x = torch.full((len(batch), max_len), PAD, dtype=torch.long)
        w = torch.zeros((len(batch), max_len), dtype=torch.float32)
        for i, (t, wt) in enumerate(zip(toks_list, weights_list)):
            L = min(len(t), max_len)
            x[i, :L] = torch.tensor(t[:L], dtype=torch.long)
            w[i, :L] = torch.tensor(wt[:L], dtype=torch.float32)
        pix = torch.stack(pix_list, dim=0)
        fpn_pix = torch.stack(fpn_list, dim=0)
        has_img = torch.tensor(has_img_list, dtype=torch.bool)
        return x, w, list(caps), pix, fpn_pix, has_img
    return _collate


@torch.no_grad()
def encode_texts(sig_proc, text_encoder, texts, device):
    inp = sig_proc(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    input_ids = inp["input_ids"]
    out = text_encoder(input_ids=input_ids)
    feats = out.last_hidden_state  # (B, 64, 1152)
    pad_id = sig_proc.tokenizer.pad_token_id
    if pad_id is not None:
        mask = (input_ids != pad_id)
        mask[:, 0] = True
    else:
        mask = torch.ones_like(input_ids, dtype=torch.bool)
    return feats, mask


@torch.no_grad()
def encode_images(vision_encoder, pixel_values, has_img, device, amp_dtype, num_patches=None):
    """
    Encode (B, 3, H, W) images with frozen SigLIP 2 vision encoder -> (B, N_patches, D) spatial patches.
    Rows where has_img[i] == False get zeros and img_mask[i, :] = False.
    """
    B = pixel_values.shape[0]
    if num_patches is None:
        _, num_patches = get_siglip_vision_grid(vision_encoder)
    hidden = int(getattr(vision_encoder.config, "hidden_size", 1152))
    img_mask = has_img.to(device).unsqueeze(1).expand(B, num_patches).contiguous()
    if not has_img.any():
        return torch.zeros((B, num_patches, hidden), dtype=amp_dtype, device=device), img_mask

    pv = pixel_values.to(device, non_blocking=True)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        out = vision_encoder(pixel_values=pv)
        patches = out.last_hidden_state  # (B, num_patches, hidden)
    patches = patches * img_mask.unsqueeze(-1).to(patches.dtype)
    return patches, img_mask


def _render_docs_via_node(docs, out_dir, prefix, svg2drawing_mjs):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_mjs), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    imgs = []
    try:
        for i, doc in enumerate(docs):
            out_png = out_dir / f"{prefix}_{i:03d}.png"
            proc.stdin.write(json.dumps({"doc": doc, "out_png": str(out_png)}) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"Render failed on {prefix}_{i}: {resp}")
            imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
    return imgs


@torch.inference_mode()
def sample_and_eval_dual(
    model, sig_proc, sig_model, val_rows, img_store, svg2drawing_mjs, out_dir, step, device, amp_dtype, canvas_store=None
):
    """
    Evaluate BOTH Dual-Mode paths:
      1. Visual-Plan-Conditioned (Option 2): 8 held-out real paintings -> PaintGPT paints them in drawing.js!
      2. Text-Only (20% dropout path): 8 prompts (4 Bird World + 4 WikiArt) -> Best-of-2 SigLIP 2 reranked.
    Saves compact JPEG sheets (< 600 KB) so they always open cleanly in any viewer.
    """
    model.eval()
    text_encoder = sig_model.text_model
    vision_encoder = sig_model.vision_model
    sample_dir = out_dir / f"samples_step_{step:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    # --- 1. Visual-Plan-Conditioned Eval (8 held-out validation paintings) ---
    if img_store is not None and val_rows:
        plan_items = []
        for r in val_rows:
            im = img_store.get_pil(r["id"])
            if im is not None:
                plan_items.append((r, im))
            if len(plan_items) >= 8:
                break

        if plan_items:
            img_size, num_patches = get_siglip_vision_grid(vision_encoder)
            p_caps = [r["caption_medium"] for r, _ in plan_items]
            p_pix = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for _, im in plan_items], dim=0)
            p_has = torch.ones(len(plan_items), dtype=torch.bool)
            t_f, t_m = encode_texts(sig_proc, text_encoder, p_caps, device)
            u_f, u_m = encode_texts(sig_proc, text_encoder, [""] * len(plan_items), device)
            i_f, i_m = encode_images(vision_encoder, p_pix, p_has, device, amp_dtype, num_patches=num_patches)

            t0 = time.perf_counter()
            if getattr(model.cfg, "use_pixel_fpn", False):
                if canvas_store is not None:
                    c_pix = torch.stack(
                        [pil_to_siglip_tensor(canvas_store.get_pil(r["id"]) or im, img_size=img_size) for r, im in plan_items],
                        dim=0,
                    )
                    p_pix_dev = torch.cat([p_pix, c_pix, p_pix - c_pix], dim=1).to(device)
                else:
                    p_pix_dev = p_pix.to(device)
            else:
                p_pix_dev = None
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                seqs = model.generate(
                    t_f, t_m,
                    uncond_feats=u_f, uncond_mask=u_m,
                    img_feats=i_f, img_mask=i_m,
                    pixel_values=p_pix_dev,
                    max_new_tokens=min(6200, model.cfg.max_seq_len - 16),
                    temperature=0.72,
                    top_p=0.92,
                    cfg_scale=1.6,
                    use_grammar=True,
                )
            gen_plan_s = (time.perf_counter() - t0) / len(plan_items)
            plan_docs = [decode_tokens(s) for s in seqs.cpu().numpy().tolist()]
            plan_toks = [sum(1 for t in s if t != PAD) for s in seqs.cpu().numpy().tolist()]
            plan_imgs = _render_docs_via_node(plan_docs, sample_dir, "plan", svg2drawing_mjs)

            # Compute PSNR + SigLIP 2 image recon cos vs original held-out painting
            orig_imgs = [im.resize((400, 400), Image.Resampling.LANCZOS) for _, im in plan_items]
            psnrs = []
            for o_im, g_im in zip(orig_imgs, plan_imgs):
                o_np = np.asarray(o_im, dtype=np.float32) / 255.0
                g_np = np.asarray(g_im.resize((400, 400), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
                psnrs.append(float(-10.0 * np.log10(((o_np - g_np) ** 2).mean() + 1e-12)))

            im_in_o = sig_proc(images=orig_imgs, return_tensors="pt").to(device)
            im_in_g = sig_proc(images=plan_imgs, return_tensors="pt").to(device)
            fo = sig_model.get_image_features(pixel_values=im_in_o["pixel_values"].float())
            fg = sig_model.get_image_features(pixel_values=im_in_g["pixel_values"].float())
            if not torch.is_tensor(fo):
                fo = fo.pooler_output
            if not torch.is_tensor(fg):
                fg = fg.pooler_output
            fo = fo.float() / fo.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            fg = fg.float() / fg.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            recon_cos = (fo * fg).sum(dim=-1).cpu().numpy().tolist()

            # Build 2x4 side-by-side JPEG sheet (each cell: Original | Painted)
            tile = 224
            sheet = Image.new("RGB", (tile * 4, (tile + 22) * 4), (248, 248, 248))
            draw = ImageDraw.Draw(sheet)
            for idx_p, ((r, _), o_im, g_im, p_val, c_val, tk, doc) in enumerate(
                zip(plan_items, orig_imgs, plan_imgs, psnrs, recon_cos, plan_toks, plan_docs)
            ):
                row_i, col_pair = divmod(idx_p, 2)
                x0 = col_pair * (tile * 2)
                y0 = row_i * (tile + 22)
                sheet.paste(o_im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 22))
                sheet.paste(g_im.resize((tile, tile), Image.Resampling.LANCZOS), (x0 + tile, y0 + 22))
                draw.text(
                    (x0 + 4, y0 + 4),
                    f"{r['id']} | PSNR={p_val:.1f}dB cos={c_val:.3f} s={len(doc['strokes'])} tok={tk}",
                    fill=(20, 20, 20),
                )
            plan_sheet_path = out_dir / f"val_plan_step_{step:06d}.jpg"
            sheet.save(plan_sheet_path, quality=90, optimize=True)

            stats.update({
                "plan_psnr": round(float(np.mean(psnrs)), 2),
                "plan_recon_cos": round(float(np.mean(recon_cos)), 4),
                "plan_mean_tokens": round(float(np.mean(plan_toks)), 1),
                "plan_gen_s": round(gen_plan_s, 2),
                "plan_sheet": str(plan_sheet_path),
            })

    # --- 2. Text-Only Eval (skip for Pass-2 Refiner since it is purely residual-conditioned) ---
    if canvas_store is not None:
        model.train()
        return stats
    prompts = [p for _, p in EVAL_PROMPTS]
    slugs = [s for s, _ in EVAL_PROMPTS]
    P = len(prompts)
    bo = 2
    rep_prompts = [p for p in prompts for _ in range(bo)]
    t_f, t_m = encode_texts(sig_proc, text_encoder, rep_prompts, device)
    u_f, u_m = encode_texts(sig_proc, text_encoder, [""] * len(rep_prompts), device)

    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        seqs_t = model.generate(
            t_f, t_m,
            uncond_feats=u_f, uncond_mask=u_m,
            img_feats=None, img_mask=None,
            max_new_tokens=min(6200, model.cfg.max_seq_len - 16),
            temperature=0.85,
            top_p=0.92,
            cfg_scale=2.2,
            use_grammar=True,
        )
    cand_docs = [decode_tokens(s) for s in seqs_t.cpu().numpy().tolist()]
    cand_toks = [sum(1 for t in s if t != PAD) for s in seqs_t.cpu().numpy().tolist()]
    cand_imgs = _render_docs_via_node(cand_docs, sample_dir, "txt", svg2drawing_mjs)

    tx_in = sig_proc(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    tx_f = sig_model.get_text_features(input_ids=tx_in["input_ids"])
    if not torch.is_tensor(tx_f):
        tx_f = tx_f.pooler_output
    tx_f = tx_f.float() / tx_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)

    im_in = sig_proc(images=cand_imgs, return_tensors="pt").to(device)
    im_f = sig_model.get_image_features(pixel_values=im_in["pixel_values"].float())
    if not torch.is_tensor(im_f):
        im_f = im_f.pooler_output
    im_f = im_f.float() / im_f.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
    all_sims = (im_f.view(P, bo, -1) * tx_f.unsqueeze(1)).sum(dim=-1).cpu().numpy()

    best_imgs, best_sims = [], []
    tile = 256
    sheet_t = Image.new("RGB", (tile * 4, (tile + 22) * 2), (248, 248, 248))
    draw_t = ImageDraw.Draw(sheet_t)
    for p_i in range(P):
        bk = int(np.argmax(all_sims[p_i]))
        gi = p_i * bo + bk
        best_imgs.append(cand_imgs[gi])
        best_sims.append(float(all_sims[p_i, bk]))
        r_i, c_i = divmod(p_i, 4)
        x0, y0 = c_i * tile, r_i * (tile + 22)
        sheet_t.paste(cand_imgs[gi].resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 22))
        draw_t.text((x0 + 4, y0 + 4), f"{slugs[p_i]} | cos={best_sims[-1]:.3f} tok={cand_toks[gi]}", fill=(20, 20, 20))
    txt_sheet_path = out_dir / f"samples_text_step_{step:06d}.jpg"
    sheet_t.save(txt_sheet_path, quality=90, optimize=True)

    stats.update({
        "text_bo2_siglip_cos": round(float(np.mean(best_sims)), 4),
        "text_sheet": str(txt_sheet_path),
    })
    model.train()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--img-bin", default="", help="Path to orig_img256.bin for Dual-Mode visual-plan conditioning")
    ap.add_argument("--img-idx", default="", help="Path to orig_img256_idx.parquet")
    ap.add_argument("--canvas-bin", default="", help="Optional partial_img256.bin for Pass-2 9-ch Residual Refiner")
    ap.add_argument("--canvas-idx", default="", help="Optional partial_img256_idx.parquet")
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--max-seq-len", type=int, default=6400)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-layers", type=int, default=18)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--img-drop", type=float, default=0.20)
    ap.add_argument("--cfg-drop", type=float, default=0.05)
    ap.add_argument("--val-count", type=int, default=128)
    ap.add_argument("--max-rows", type=int, default=0, help="Optional row cap for fast smoke tests")
    ap.add_argument("--siglip-ckpt", default="google/siglip2-so400m-patch14-224", help="Frozen SigLIP 2 model ID")
    ap.add_argument("--init-ckpt", default="", help="Optional warm-start checkpoint when checkpoint_latest.pt is absent")
    ap.add_argument("--use-pixel-fpn", action="store_true", help="Enable trainable multi-scale pixel Conv/FPN stem")
    ap.add_argument("--detail-weight", type=float, default=1.0, help="Loss multiplier (>1) for L2 & small L1 strokes")
    ap.add_argument("--stop-file", default="", help="If this file appears, save checkpoint_latest.pt and exit cleanly")
    ap.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N evals without improvement (0=off)")
    ap.add_argument("--early-stop-min-delta", type=float, default=0.001, help="Min val_loss drop to reset patience")
    ap.add_argument("--early-stop-min-step", type=int, default=12000, help="Earliest step to allow early stopping")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--grad-checkpoint", action="store_true")
    args = ap.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_volta = (torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] < 8)
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo" if is_volta else "nccl")
    is_main = (rank == 0)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if is_volta:
        torch.backends.cudnn.enabled = False
    amp_dtype = torch.float16 if is_volta else torch.bfloat16
    use_scaler = (torch.cuda.is_available() and is_volta)
    if is_main:
        gpu_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu"
        eff_bs = args.batch_size * args.grad_accum * world_size
        print(
            f"Dual-Mode PaintGPT v3 Training on {world_size}x {gpu_name} | amp={amp_dtype} | "
            f"eff_batch={eff_bs} | max_seq_len={args.max_seq_len} | grad_ckpt={args.grad_checkpoint}",
            flush=True,
        )

    img_store = None
    if args.img_bin and args.img_idx and Path(args.img_bin).exists() and Path(args.img_idx).exists():
        img_store = Img256Store(args.img_bin, args.img_idx)
        if is_main:
            print(f"Loaded Img256Store: {len(img_store.index):,} original 256x256 paintings", flush=True)
    canvas_store = None
    if args.canvas_bin and args.canvas_idx and Path(args.canvas_bin).exists() and Path(args.canvas_idx).exists():
        canvas_store = Img256Store(args.canvas_bin, args.canvas_idx)
        if is_main:
            print(f"Loaded CanvasStore (Pass-2 Residual Refiner): {len(canvas_store.index):,} partial canvases", flush=True)

    # Stream Parquet batches per DDP rank (avoids PyArrow 2GB string offset overflow & keeps RAM low)
    t0 = time.perf_counter()
    pq_paths = [p.strip() for p in args.parquet.split(",") if p.strip()]
    cols = ["id", "caption_short", "caption_medium", "caption_detailed", "drawing_json"]
    n_total = sum(pq.ParquetFile(p).metadata.num_rows for p in pq_paths)
    if args.max_rows > 0:
        n_total = min(n_total, args.max_rows)
    rng_split = np.random.default_rng(1337)
    perm = rng_split.permutation(n_total)
    val_set = set(int(i) for i in perm[: args.val_count])
    train_idxs_all = perm[args.val_count :]
    my_train_set = set(int(i) for i in (train_idxs_all[rank::world_size] if is_ddp else train_idxs_all))

    train_rows, val_rows = [], []
    g_idx = 0
    for p in pq_paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            for r in batch.to_pylist():
                if g_idx >= n_total:
                    break
                if g_idx in my_train_set:
                    train_rows.append(r)
                elif is_main and g_idx in val_set:
                    val_rows.append(r)
                g_idx += 1
            if g_idx >= n_total:
                break
    gc.collect()
    if is_main:
        print(
            f"Loaded {n_total:,} paintings in {time.perf_counter()-t0:.1f}s "
            f"(my_rank_rows={len(train_rows):,}, val={len(val_rows)})",
            flush=True,
        )

    # Frozen SigLIP 2 (both text encoder + spatial vision patch encoder)
    sig_ckpt = args.siglip_ckpt
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in sig_model.parameters():
        p.requires_grad_(False)
    text_encoder = sig_model.text_model
    vision_encoder = sig_model.vision_model
    img_size, img_patches = get_siglip_vision_grid(vision_encoder)
    if is_main:
        g_side = int(round(math.sqrt(img_patches)))
        print(f"Frozen SigLIP 2: {sig_ckpt} -> {img_size}x{img_size} ({g_side}x{g_side} = {img_patches} patches)", flush=True)

    train_ds = PaintingDataset(
        train_rows, img_store=img_store, canvas_store=canvas_store, max_seq_len=args.max_seq_len, img_size=img_size,
        augment=True, img_drop=args.img_drop, cfg_drop=args.cfg_drop, detail_weight=args.detail_weight,
    )
    val_ds = PaintingDataset(
        val_rows, img_store=img_store, canvas_store=canvas_store, max_seq_len=args.max_seq_len, img_size=img_size,
        augment=False, img_drop=0.0, cfg_drop=0.0, detail_weight=1.0,
    ) if is_main else None
    collate = make_collate_fn(args.max_seq_len)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=1, pin_memory=True, collate_fn=collate,
    ) if is_main else None

    fpn_in_ch = 9 if canvas_store is not None else 3
    use_fpn = bool(args.use_pixel_fpn or (canvas_store is not None))
    cfg = PaintGPTConfig(
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        img_patches=img_patches,
        use_pixel_fpn=use_fpn,
        fpn_in_ch=fpn_in_ch,
        dropout=0.08,
    )
    raw_model = PaintGPT(cfg).to(device)
    raw_model.grad_checkpointing = bool(args.grad_checkpoint)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(
            f"Dual-Mode PaintGPT params: {n_params / 1e6:.2f}M | detail_weight={args.detail_weight} | config={asdict(cfg)}",
            flush=True,
        )

    decay_params = [p for n, p in raw_model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in raw_model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.10}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(interpolate_img_pos_state_dict(ck["model"], img_patches))
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        if is_main:
            print(f"Resumed from {ckpt_latest} at step {start_step}", flush=True)
    elif args.init_ckpt and Path(args.init_ckpt).exists():
        ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        old_p = ck["model"]["img_pos"].shape[1] if "img_pos" in ck["model"] else img_patches
        sd_init = interpolate_img_pos_state_dict(ck["model"], img_patches)
        sd_init = adapt_fpn_state_dict(sd_init, fpn_in_ch)
        missing, unexpected = raw_model.load_state_dict(sd_init, strict=False)
        bad_missing = [k for k in missing if not (k.startswith("pixel_fpn.") or k == "fpn_scale")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Warm-start key mismatch: bad_missing={bad_missing}, unexpected={unexpected}")
        if is_main:
            print(
                f"Warm-started weights from {args.init_ckpt} (step={ck.get('step', '?')}, "
                f"img_pos {old_p} -> {img_patches}, new_fpn_keys={len(missing)})",
                flush=True,
            )

    model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_model

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    metrics_path = out_dir / "metrics.jsonl"
    best_val_loss = float("inf")
    no_improve_evals = 0
    if metrics_path.exists():
        try:
            for line in metrics_path.read_text().splitlines():
                if not line.strip():
                    continue
                rec_prev = json.loads(line)
                v_prev = rec_prev.get("val_loss_plan")
                if v_prev is None:
                    v_prev = rec_prev.get("val_loss_text")
                if v_prev is not None and float(v_prev) < best_val_loss:
                    best_val_loss = float(v_prev)
        except Exception:
            pass
    train_iter = iter(train_loader)
    t_log = time.perf_counter()
    running_loss = 0.0
    model.train()

    for step in range(start_step + 1, args.steps + 1):
        lr = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(args.grad_accum):
            try:
                x, w, caps, pix, fpn_pix, has_img = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, w, caps, pix, fpn_pix, has_img = next(train_iter)

            x = x.to(device, non_blocking=True)
            inp, tgt = x[:, :-1], x[:, 1:]
            lw = w[:, 1:].to(device, non_blocking=True) if args.detail_weight > 1.0 else None
            t_feats, t_mask = encode_texts(sig_proc, text_encoder, caps, device)
            if img_store is not None:
                i_feats, i_mask = encode_images(vision_encoder, pix, has_img, device, amp_dtype)
                pix_dev = fpn_pix.to(device, non_blocking=True) if cfg.use_pixel_fpn else None
            else:
                i_feats, i_mask, pix_dev = None, None, None

            sync_ctx = model.no_sync() if (is_ddp and acc_i < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    _, loss = model(
                        inp, t_feats, text_mask=t_mask, img_feats=i_feats, img_mask=i_mask,
                        pixel_values=pix_dev, targets=tgt, loss_weights=lw,
                    )
                    loss_scaled = loss / args.grad_accum
                scaler.scale(loss_scaled).backward()
            step_loss += float(loss.item()) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running_loss += step_loss

        if is_main and (step % 20 == 0 or step == 1):
            dt = time.perf_counter() - t_log
            avg_l = running_loss / (20 if step % 20 == 0 else 1)
            running_loss = 0.0
            t_log = time.perf_counter()
            print(f"step {step}/{args.steps} | train_loss={avg_l:.4f} | lr={lr:.2e} | {dt:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            if is_ddp:
                dist.barrier()
            if is_main:
                raw_model.eval()
                val_plan_losses, val_text_losses = [], []
                with torch.inference_mode():
                    for vx, _vw, vcaps, vpix, vfpn_pix, vhas in val_loader:
                        vx = vx.to(device, non_blocking=True)
                        vf, vm = encode_texts(sig_proc, text_encoder, vcaps, device)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                            if img_store is not None:
                                vif, vim = encode_images(vision_encoder, vpix, vhas, device, amp_dtype)
                                vpix_dev = vfpn_pix.to(device, non_blocking=True) if cfg.use_pixel_fpn else None
                                _, vl_p = raw_model(
                                    vx[:, :-1], vf, text_mask=vm, img_feats=vif, img_mask=vim,
                                    pixel_values=vpix_dev, targets=vx[:, 1:],
                                )
                                val_plan_losses.append(float(vl_p.item()))
                            _, vl_t = raw_model(vx[:, :-1], vf, text_mask=vm, img_feats=None, img_mask=None, targets=vx[:, 1:])
                            val_text_losses.append(float(vl_t.item()))

                v_plan = float(np.mean(val_plan_losses)) if val_plan_losses else float("nan")
                v_text = float(np.mean(val_text_losses))
                v_key = v_plan if val_plan_losses else v_text
                rec = {
                    "step": step,
                    "val_loss_plan": round(v_plan, 4) if val_plan_losses else None,
                    "val_loss_text": round(v_text, 4),
                    "lr": round(lr, 7),
                }
                print(f"EVAL step {step}/{args.steps} | val_loss_plan={v_plan:.4f} | val_loss_text={v_text:.4f}", flush=True)
                if v_key < best_val_loss - args.early_stop_min_delta:
                    no_improve_evals = 0
                elif step >= args.early_stop_min_step:
                    no_improve_evals += 1

                if v_key < best_val_loss:
                    best_val_loss = v_key
                    tmp_b = out_dir / "checkpoint_best.pt.tmp"
                    torch.save({"step": step, "val_loss": v_key, "cfg": asdict(cfg), "model": raw_model.state_dict()}, tmp_b)
                    tmp_b.rename(out_dir / "checkpoint_best.pt")

                if step % args.sample_every == 0 or step == args.steps:
                    s_stats = sample_and_eval_dual(
                        raw_model, sig_proc, sig_model, val_rows, img_store, args.svg2drawing, out_dir, step, device, amp_dtype,
                        canvas_store=canvas_store,
                    )
                    rec.update(s_stats)
                    print(f"SAMPLES step {step}/{args.steps} | {json.dumps(s_stats)}", flush=True)

                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps(rec) + "\n")
                raw_model.train()
            if is_ddp:
                dist.barrier()

            if args.early_stop_patience > 0:
                b_dev = "cpu" if is_volta else device
                es_flag = torch.tensor(
                    [1 if (is_main and step >= args.early_stop_min_step and no_improve_evals >= args.early_stop_patience) else 0],
                    dtype=torch.int32, device=b_dev,
                )
                if is_ddp:
                    dist.broadcast(es_flag, src=0)
                if int(es_flag.item()) == 1:
                    if is_main:
                        print(
                            f"EARLY STOP at step {step}/{args.steps}: no val_loss improvement >= {args.early_stop_min_delta} "
                            f"for {no_improve_evals} evals (best={best_val_loss:.4f}). Saving checkpoint and exiting cleanly.",
                            flush=True,
                        )
                        tmp_ck = out_dir / "checkpoint_latest.pt.tmp"
                        torch.save({"step": step, "cfg": asdict(cfg), "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp_ck)
                        tmp_ck.rename(ckpt_latest)
                    if is_ddp:
                        dist.barrier()
                    break

        if is_main and (step % args.save_every == 0 or step == args.steps):
            tmp_ck = out_dir / "checkpoint_latest.pt.tmp"
            torch.save({"step": step, "cfg": asdict(cfg), "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp_ck)
            tmp_ck.rename(ckpt_latest)

        if args.stop_file and (step % 5 == 0):
            b_dev = "cpu" if is_volta else device
            should_stop = torch.tensor([1 if (is_main and Path(args.stop_file).exists()) else 0], dtype=torch.int32, device=b_dev)
            if is_ddp:
                dist.broadcast(should_stop, src=0)
            if int(should_stop.item()) == 1:
                if is_main:
                    print(f"STOP FILE DETECTED ({args.stop_file}) at step {step}: saving checkpoint and yielding cleanly!", flush=True)
                    tmp_ck = out_dir / "checkpoint_latest.pt.tmp"
                    torch.save({"step": step, "cfg": asdict(cfg), "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp_ck)
                    tmp_ck.rename(ckpt_latest)
                if is_ddp:
                    dist.barrier()
                break

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        (out_dir / "COMPLETE").touch()
        print(f"Dual-Mode PaintGPT v3 training COMPLETE: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
