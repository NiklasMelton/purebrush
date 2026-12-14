"""
Dual-Mode v3 PaintGPT Post-Training (Upgraded v2 + Multi-GPU DDP):
  Spatial Patch + Global Realism Discriminator & Multi-Scale Fidelity GRPO.
  - Supports both 1-GPU and multi-GPU `torchrun` DDP (each GPU generates & renders
    `prompts_per_step * group_size` rollouts in parallel for near-linear speedup!).
  - Auto-matches the checkpoint's SigLIP 2 resolution (224px/16x16 or 384px/27x27).
  - Pre-trains a dual-head PatchGAN + Global realism discriminator on real original paintings
    vs. initial SFT rollouts before step 1 so it starts calibrated.
  - Optimizes 3-term reward over G rollouts per visual plan:
      R = w_fid  * R_fid(render, plan)      # global SigLIP2 + 27x27 patch-wise cos + PSNR + multi-scale Sobel
        + w_real * D_real(render)           # 0.5 * Global + 0.5 * Spatial PatchGAN realism vs original paintings
        + w_text * cos_SigLIP2(render, cap) # prompt alignment
  - Preemption-safe: resumes from checkpoint_grpo_latest.pt if present.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402
from paintgpt.tokenizer import PAD, decode_tokens  # noqa: E402
from paintgpt.train import (  # noqa: E402
    Img256Store,
    encode_images,
    encode_texts,
    get_siglip_vision_grid,
    pil_to_siglip_tensor,
    sample_and_eval_dual,
)


class PatchAndGlobalArtDiscriminator(nn.Module):
    """
    Dual-head realism discriminator trained on ORIGINAL paintings vs PaintGPT rollouts:
      1. Global semantic head over SigLIP 2 pooled features (1152-d).
      2. Spatial PatchGAN head over SigLIP 2 2D patch grid (grid x grid x 1152) with 3x3 convs
         to directly penalize polygonal facets, flat cutouts, and jagged local contours.
    """

    def __init__(self, dim=1152, grid=27, hidden=512):
        super().__init__()
        self.grid = int(grid)
        self.global_head = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.patch_head = nn.Sequential(
            nn.Conv2d(dim, 256, kernel_size=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 1, kernel_size=3, padding=1),
        )

    def forward(self, global_feats, patch_feats):
        g_logit = self.global_head(global_feats).squeeze(-1)
        B, N, D = patch_feats.shape
        p_map = patch_feats.transpose(1, 2).contiguous().view(B, D, self.grid, self.grid)
        p_logit = self.patch_head(p_map).mean(dim=(1, 2, 3))
        return g_logit, p_logit


class RenderPool:
    def __init__(self, svg2drawing_mjs, n_workers=3):
        self.procs = [
            subprocess.Popen(
                ["node", str(svg2drawing_mjs), "--render-worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
            )
            for _ in range(n_workers)
        ]

    def render_docs(self, docs, tmp_dir):
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        n_w = len(self.procs)
        out_paths = [tmp_dir / f"r_{i}.png" for i in range(len(docs))]
        for i, (doc, p) in enumerate(zip(docs, out_paths)):
            self.procs[i % n_w].stdin.write(json.dumps({"doc": doc, "out_png": str(p)}) + "\n")
        for proc in self.procs:
            proc.stdin.flush()
        imgs = []
        for i, p in enumerate(out_paths):
            resp = json.loads(self.procs[i % n_w].stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"Render error: {resp}")
            imgs.append(Image.open(p).convert("RGB"))
        return imgs

    def close(self):
        for proc in self.procs:
            try:
                proc.stdin.close()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


@torch.no_grad()
def siglip_img_global_and_patches(sig_model, pil_imgs, device, img_size, amp_dtype, bs=32):
    g_out, p_out = [], []
    for i in range(0, len(pil_imgs), bs):
        batch_pils = pil_imgs[i : i + bs]
        pv = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for im in batch_pils], dim=0).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            v_out = sig_model.vision_model(pixel_values=pv)
        g = v_out.pooler_output.float()
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        p = v_out.last_hidden_state.float()
        p = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        g_out.append(g)
        p_out.append(p)
    return torch.cat(g_out, dim=0), torch.cat(p_out, dim=0)


@torch.no_grad()
def siglip_txt_feats(sig_proc, sig_model, texts, device):
    inp = sig_proc(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    f = sig_model.get_text_features(input_ids=inp["input_ids"])
    if not torch.is_tensor(f):
        f = f.pooler_output
    f = f.float()
    return f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _sobel_cos(o_rgb, r_rgb, sz):
    o = cv2.resize(o_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
    r = cv2.resize(r_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
    og = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rg = cv2.cvtColor(r, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    eo = np.hypot(cv2.Sobel(og, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(og, cv2.CV_32F, 0, 1, ksize=3))
    er = np.hypot(cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3))
    eo_f, er_f = eo.ravel(), er.ravel()
    return float(np.dot(eo_f, er_f) / (np.linalg.norm(eo_f) * np.linalg.norm(er_f) + 1e-8))


def psnr_and_edge_score(orig_pil, ren_pil):
    o_u8 = np.asarray(orig_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.uint8)
    r_u8 = np.asarray(ren_pil.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.uint8)
    o = o_u8.astype(np.float32) / 255.0
    r = r_u8.astype(np.float32) / 255.0
    psnr = float(-10.0 * np.log10(((o - r) ** 2).mean() + 1e-12))
    edge_cos = 0.5 * _sobel_cos(o_u8, r_u8, 256) + 0.5 * _sobel_cos(o_u8, r_u8, 128)
    return psnr, edge_cos


def seq_logprobs(model, seqs, t_feats, t_mask, i_feats, i_mask, amp_dtype):
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        logits, _ = model(inp, t_feats, text_mask=t_mask, img_feats=i_feats, img_mask=i_mask)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    valid = (tgt != PAD).float()
    return tok_lp, valid


def train_disc_steps(disc, opt_disc, real_g_cpu, real_p_cpu, fake_buf, rng, device, n_steps=4, bs=32):
    """Run n_steps of dual-head (global + spatial PatchGAN) discriminator updates (DDP-safe)."""
    disc.train()
    n_real = real_g_cpu.shape[0]
    n_fake = len(fake_buf)
    if n_fake < 4:
        return 0.5, 0.5, 0.5
    bs_d = min(bs, n_fake, n_real)
    last_acc, last_pr, last_pf = 0.5, 0.5, 0.5
    for _ in range(n_steps):
        r_idx = rng.integers(0, n_real, size=bs_d)
        f_idx = rng.integers(0, n_fake, size=bs_d)
        rg = real_g_cpu[r_idx].float().to(device, non_blocking=True)
        rp = real_p_cpu[r_idx].float().to(device, non_blocking=True)
        fg = torch.stack([fake_buf[int(k)][0] for k in f_idx]).float().to(device, non_blocking=True)
        fp = torch.stack([fake_buf[int(k)][1] for k in f_idx]).float().to(device, non_blocking=True)

        opt_disc.zero_grad(set_to_none=True)
        g_r, p_r = disc(rg + 0.03 * torch.randn_like(rg), rp + 0.03 * torch.randn_like(rp))
        g_f, p_f = disc(fg + 0.03 * torch.randn_like(fg), fp + 0.03 * torch.randn_like(fp))
        y_r = torch.full((bs_d,), 0.90, device=device)
        y_f = torch.full((bs_d,), 0.10, device=device)
        loss_g = F.binary_cross_entropy_with_logits(g_r, y_r) + F.binary_cross_entropy_with_logits(g_f, y_f)
        loss_p = F.binary_cross_entropy_with_logits(p_r, y_r) + F.binary_cross_entropy_with_logits(p_f, y_f)
        loss_d = 0.5 * loss_g + 0.5 * loss_p
        loss_d.backward()
        torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt_disc.step()

        with torch.no_grad():
            pr = 0.5 * torch.sigmoid(g_r) + 0.5 * torch.sigmoid(p_r)
            pf = 0.5 * torch.sigmoid(g_f) + 0.5 * torch.sigmoid(p_f)
            acc = 0.5 * ((pr > 0.5).float().mean() + (pf < 0.5).float().mean())
            last_acc = float(acc.item())
            last_pr = float(pr.mean().item())
            last_pf = float(pf.mean().item())
    return last_acc, last_pr, last_pf


def ddp_mean(vals, device, is_ddp, world_size):
    t = torch.tensor(vals, dtype=torch.float32, device=device)
    if is_ddp:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= float(world_size)
    return t.cpu().tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--siglip-ckpt", default="", help="Auto-detected from init-ckpt img_patches if empty")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=1, help="Prompts per GPU per step")
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--disc-temp", type=float, default=3.0)
    ap.add_argument("--disc-warmup-rollouts", type=int, default=48, help="Total warmup rollouts split across GPUs")
    ap.add_argument("--disc-warmup-steps", type=int, default=35)
    ap.add_argument("--w-fid", type=float, default=0.45)
    ap.add_argument("--w-real", type=float, default=0.40)
    ap.add_argument("--w-text", type=float, default=0.15)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--sample-every", type=int, default=40)
    ap.add_argument("--real-bank", type=int, default=800, help="Real paintings cached per GPU")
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

    # Load init checkpoint config first so we auto-match SigLIP 2 resolution (224 vs 384)
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = PaintGPTConfig(**ck["cfg"])
    if args.siglip_ckpt:
        sig_ckpt = args.siglip_ckpt
    else:
        sig_ckpt = (
            "google/siglip2-so400m-patch14-384"
            if getattr(cfg, "img_patches", 256) == 729
            else "google/siglip2-so400m-patch14-224"
        )
    if is_main:
        gpu_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu"
        eff_roll = world_size * args.prompts_per_step * args.group_size
        print(
            f"Dual-Mode v3 GRPO (PatchGAN+Global) on {world_size}x {gpu_name} | "
            f"eff_rollouts={eff_roll}/step ({args.prompts_per_step}x{args.group_size}/gpu) | "
            f"amp={amp_dtype} siglip={sig_ckpt} img_patches={cfg.img_patches}",
            flush=True,
        )

    img_store = Img256Store(args.img_bin, args.img_idx)
    tbl = pq.read_table(args.parquet, columns=["id", "caption_medium"])
    all_rows = tbl.to_pylist()
    rng_split = np.random.default_rng(1337)
    perm = rng_split.permutation(len(all_rows))
    val_rows = [all_rows[int(i)] for i in perm[:64]]
    train_rows = [all_rows[int(i)] for i in perm[64:]]
    if is_main:
        print(f"Loaded {len(train_rows):,} train & {len(val_rows)} val prompt/image IDs", flush=True)

    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in sig_model.parameters():
        p.requires_grad_(False)
    img_size, num_patches = get_siglip_vision_grid(sig_model.vision_model)
    grid_side = int(round(math.sqrt(num_patches)))
    assert num_patches == cfg.img_patches, f"SigLIP patches {num_patches} != ckpt img_patches {cfg.img_patches}"

    # Precompute real original-artwork bank per GPU (different random subset per rank -> 4x broader real bank!)
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026 + rank * 9973)
    real_pils = []
    for idx in rng.choice(len(train_rows), size=min(args.real_bank + 200, len(train_rows)), replace=False):
        im = img_store.get_pil(train_rows[int(idx)]["id"])
        if im is not None:
            real_pils.append(im)
        if len(real_pils) >= args.real_bank:
            break
    real_g_list, real_p_list = [], []
    for i in range(0, len(real_pils), 32):
        g_b, p_b = siglip_img_global_and_patches(sig_model, real_pils[i : i + 32], device, img_size, amp_dtype, bs=32)
        real_g_list.append(g_b.half().cpu())
        real_p_list.append(p_b.half().cpu())
    real_g_cpu = torch.cat(real_g_list, dim=0)
    real_p_cpu = torch.cat(real_p_list, dim=0)
    if is_main:
        print(
            f"Cached {real_g_cpu.shape[0]} real-artwork global+patch ({grid_side}x{grid_side}) features/GPU "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    del real_pils, real_g_list, real_p_list

    # Load policy & frozen reference model
    raw_policy = PaintGPT(cfg).to(device)
    raw_policy.load_state_dict(ck["model"])
    raw_policy.grad_checkpointing = True

    ref_model = PaintGPT(cfg).to(device).eval()
    ref_model.load_state_dict(ck["model"])
    for p in ref_model.parameters():
        p.requires_grad_(False)
    if is_main:
        print(f"Loaded base checkpoint (step={ck.get('step', '?')}) -> {sum(p.numel() for p in raw_policy.parameters())/1e6:.2f}M params", flush=True)

    raw_disc = PatchAndGlobalArtDiscriminator(dim=1152, grid=grid_side, hidden=512).to(device)
    opt_pol = torch.optim.AdamW(raw_policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    opt_disc = torch.optim.AdamW(raw_disc.parameters(), lr=args.disc_lr, betas=(0.5, 0.999), weight_decay=1e-4)
    fake_buf = deque(maxlen=1024)

    start_step = 0
    best_score = -1e9
    ckpt_latest = out_dir / "checkpoint_grpo_latest.pt"
    if ckpt_latest.exists():
        ck_l = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_policy.load_state_dict(ck_l["model"])
        if "opt_pol" in ck_l:
            opt_pol.load_state_dict(ck_l["opt_pol"])
        if "disc" in ck_l:
            raw_disc.load_state_dict(ck_l["disc"])
        if "opt_disc" in ck_l:
            opt_disc.load_state_dict(ck_l["opt_disc"])
        start_step = int(ck_l.get("step", 0))
        best_score = float(ck_l.get("best_score", -1e9))
        if is_main:
            print(f"Resumed GRPO from {ckpt_latest} at step {start_step} (best_score={best_score:.4f})", flush=True)

    policy = DDP(raw_policy, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_policy
    disc = DDP(raw_disc, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_disc

    rank_tmp = Path(args.tmp_dir) / f"rank{rank}"
    pool = RenderPool(args.svg2drawing, n_workers=3)
    metrics_path = out_dir / "grpo_metrics.jsonl"
    last_d_acc = 0.5

    try:
        # 0. Baseline eval (rank 0) & parallel Discriminator Pre-Training Warmup (all ranks!)
        if start_step == 0:
            if is_main:
                s0 = sample_and_eval_dual(raw_policy, sig_proc, sig_model, val_rows, img_store, args.svg2drawing, out_dir, 0, device, amp_dtype)
                print(f"BASELINE step 0/{args.steps} | {json.dumps(s0)}", flush=True)
                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps({"step": 0, **s0}) + "\n")
                best_score = float(s0.get("plan_recon_cos", 0.0)) + 0.02 * float(s0.get("plan_psnr", 0.0))
            if is_ddp:
                dist.barrier()

            t_w = time.perf_counter()
            raw_policy.eval()
            n_w_local = max(8, math.ceil(args.disc_warmup_rollouts / world_size))
            bs_w = 6
            collected = 0
            while collected < n_w_local:
                cur_b = min(bs_w, n_w_local - collected)
                w_items = []
                while len(w_items) < cur_b:
                    r = train_rows[int(rng.integers(0, len(train_rows)))]
                    im = img_store.get_pil(r["id"])
                    if im is not None:
                        w_items.append((r, im))
                w_caps = [r["caption_medium"] for r, _ in w_items]
                w_origs = [im for _, im in w_items]
                tf_w, tm_w = encode_texts(sig_proc, sig_model.text_model, w_caps, device)
                uf_w, um_w = encode_texts(sig_proc, sig_model.text_model, [""] * cur_b, device)
                pix_w = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for im in w_origs], dim=0)
                if_w, im_w = encode_images(sig_model.vision_model, pix_w, torch.ones(cur_b, dtype=torch.bool), device, amp_dtype, num_patches=num_patches)
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                        seqs_w = raw_policy.generate(
                            tf_w, tm_w, uncond_feats=uf_w, uncond_mask=um_w,
                            img_feats=if_w, img_mask=im_w,
                            max_new_tokens=min(args.max_new_tokens, cfg.max_seq_len - 16),
                            temperature=0.80, top_p=0.92, cfg_scale=1.5, use_grammar=True,
                        )
                docs_w = [decode_tokens(s) for s in seqs_w.cpu().numpy().tolist()]
                pils_w = pool.render_docs(docs_w, rank_tmp)
                fg_w, fp_w = siglip_img_global_and_patches(sig_model, pils_w, device, img_size, amp_dtype, bs=16)
                for g_row, p_row in zip(fg_w.half().cpu(), fp_w.half().cpu()):
                    fake_buf.append((g_row, p_row))
                collected += cur_b

            if is_ddp:
                dist.barrier()
            loc_acc, loc_pr, loc_pf = train_disc_steps(
                disc, opt_disc, real_g_cpu, real_p_cpu, fake_buf, rng, device,
                n_steps=args.disc_warmup_steps, bs=16 if is_ddp else 32,
            )
            last_d_acc, pr_w, pf_w = ddp_mean([loc_acc, loc_pr, loc_pf], device, is_ddp, world_size)
            if is_main:
                print(
                    f"DISC WARMUP ({n_w_local*world_size} total rollouts, {args.disc_warmup_steps} steps in {time.perf_counter()-t_w:.1f}s) | "
                    f"d_acc={last_d_acc:.3f} d_real={pr_w:.3f} d_fake={pf_w:.3f}",
                    flush=True,
                )

        for step in range(start_step + 1, args.steps + 1):
            t_s = time.perf_counter()
            P, G = args.prompts_per_step, args.group_size
            picked = []
            while len(picked) < P:
                r = train_rows[int(rng.integers(0, len(train_rows)))]
                im = img_store.get_pil(r["id"])
                if im is not None:
                    picked.append((r, im))

            caps = [r["caption_medium"] for r, _ in picked]
            orig_pils = [im for _, im in picked]
            rep_caps = [c for c in caps for _ in range(G)]
            rep_origs = [im for im in orig_pils for _ in range(G)]

            t_f, t_m = encode_texts(sig_proc, sig_model.text_model, rep_caps, device)
            u_f, u_m = encode_texts(sig_proc, sig_model.text_model, [""] * (P * G), device)
            pix = torch.stack([pil_to_siglip_tensor(im, img_size=img_size) for im in rep_origs], dim=0)
            has_img = torch.ones(P * G, dtype=torch.bool)
            i_f, i_m = encode_images(sig_model.vision_model, pix, has_img, device, amp_dtype, num_patches=num_patches)

            # 1. Sample G rollouts per visual plan (parallel across all GPUs!)
            raw_policy.eval()
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    seqs = raw_policy.generate(
                        t_f, t_m,
                        uncond_feats=u_f, uncond_mask=u_m,
                        img_feats=i_f, img_mask=i_m,
                        max_new_tokens=min(args.max_new_tokens, cfg.max_seq_len - 16),
                        temperature=0.82,
                        top_p=0.92,
                        cfg_scale=1.5,
                        use_grammar=True,
                    )

            # 2. Render rollouts & compute multi-scale fidelity + prompt alignment
            docs = [decode_tokens(s) for s in seqs.cpu().numpy().tolist()]
            ren_pils = pool.render_docs(docs, rank_tmp)

            ren_g, ren_p = siglip_img_global_and_patches(sig_model, ren_pils, device, img_size, amp_dtype, bs=16)
            orig_g, orig_p = siglip_img_global_and_patches(sig_model, orig_pils, device, img_size, amp_dtype, bs=16)
            orig_g_rep = orig_g.repeat_interleave(G, dim=0)
            orig_p_rep = orig_p.repeat_interleave(G, dim=0)
            txt_f = siglip_txt_feats(sig_proc, sig_model, caps, device).repeat_interleave(G, dim=0)

            r_cos_img = (ren_g * orig_g_rep).sum(dim=-1).cpu().numpy()
            r_cos_patch = (ren_p * orig_p_rep).sum(dim=-1).mean(dim=-1).cpu().numpy()
            r_cos_txt = (ren_g * txt_f).sum(dim=-1).cpu().numpy()
            psnrs, edges = [], []
            for o_im, r_im in zip(rep_origs, ren_pils):
                p_v, e_v = psnr_and_edge_score(o_im, r_im)
                psnrs.append(p_v)
                edges.append(e_v)
            psnrs_np = np.array(psnrs, dtype=np.float32)
            edges_np = np.array(edges, dtype=np.float32)
            r_fid = (
                0.45 * r_cos_img
                + 0.25 * r_cos_patch
                + 0.15 * np.clip(psnrs_np / 25.0, 0.0, 1.2)
                + 0.15 * edges_np
            )

            # 3. Synchronized adaptive online update of Dual-Head Realism Discriminator
            for g_row, p_row in zip(ren_g.detach().half().cpu(), ren_p.detach().half().cpu()):
                fake_buf.append((g_row, p_row))
            d_steps = 4 if last_d_acc < 0.90 else 1
            loc_acc, loc_pr, loc_pf = train_disc_steps(
                disc, opt_disc, real_g_cpu, real_p_cpu, fake_buf, rng, device,
                n_steps=d_steps, bs=16 if is_ddp else 32,
            )
            last_d_acc, d_pr, d_pf = ddp_mean([loc_acc, loc_pr, loc_pf], device, is_ddp, world_size)

            raw_disc.eval()
            with torch.no_grad():
                g_log, p_log = raw_disc(ren_g, ren_p)
                r_real_g = torch.sigmoid(g_log / args.disc_temp)
                r_real_p = torch.sigmoid(p_log / args.disc_temp)
                r_real = (0.5 * r_real_g + 0.5 * r_real_p).cpu().numpy()

            r_tot = args.w_fid * r_fid + args.w_real * r_real + args.w_text * r_cos_txt
            r_grp = r_tot.reshape(P, G)
            adv = (r_grp - r_grp.mean(axis=1, keepdims=True)) / (r_grp.std(axis=1, keepdims=True) + 1e-6)
            adv_flat = torch.from_numpy(adv.reshape(-1)).float().to(device).clone()

            # 4. DDP GRPO policy gradient update (micro-batched mb=2, sync only on final micro-batch)
            seqs_c = seqs.detach().clone()
            t_fc, t_mc = t_f.detach().clone(), t_m.detach().clone()
            i_fc, i_mc = i_f.detach().clone(), i_m.detach().clone()

            policy.train()
            opt_pol.zero_grad(set_to_none=True)
            total_kl = 0.0
            N_roll = P * G
            mb = 2
            for b0 in range(0, N_roll, mb):
                b1 = min(N_roll, b0 + mb)
                with torch.no_grad():
                    ref_lp, valid = seq_logprobs(
                        ref_model, seqs_c[b0:b1], t_fc[b0:b1], t_mc[b0:b1], i_fc[b0:b1], i_mc[b0:b1], amp_dtype
                    )
                    ref_lp = ref_lp.detach().clone()
                    valid = valid.detach().clone()

                sync_ctx = policy.no_sync() if (is_ddp and b1 < N_roll) else torch.enable_grad()
                with sync_ctx:
                    pol_lp, _ = seq_logprobs(
                        policy, seqs_c[b0:b1], t_fc[b0:b1], t_mc[b0:b1], i_fc[b0:b1], i_mc[b0:b1], amp_dtype
                    )
                    kl_tok = torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0
                    kl_seq = (kl_tok * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
                    lp_seq = (pol_lp * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
                    pg_loss = -(adv_flat[b0:b1] * lp_seq).sum() / N_roll
                    kl_loss = kl_seq.sum() / N_roll
                    loss = pg_loss + args.beta_kl * kl_loss
                    loss.backward()
                total_kl += float(kl_loss.item())

            torch.nn.utils.clip_grad_norm_(raw_policy.parameters(), 1.0)
            opt_pol.step()

            m_r, m_fid, m_psnr, m_rcos, m_pcos, m_real, m_rstd, m_tcos, m_kl = ddp_mean(
                [
                    float(r_tot.mean()), float(r_fid.mean()), float(psnrs_np.mean()),
                    float(r_cos_img.mean()), float(r_cos_patch.mean()), float(r_real.mean()),
                    float(r_real.std()), float(r_cos_txt.mean()), total_kl,
                ],
                device, is_ddp, world_size,
            )
            dt = time.perf_counter() - t_s
            if is_main:
                print(
                    f"step {step}/{args.steps} | R={m_r:.4f} (fid={m_fid:.3f} psnr={m_psnr:.1f}dB "
                    f"rcos={m_rcos:.3f} pcos={m_pcos:.3f} real={m_real:.3f}±{m_rstd:.3f} "
                    f"tcos={m_tcos:.3f}) | disc(acc={last_d_acc:.2f} r={d_pr:.2f} f={d_pf:.2f}) | kl={m_kl:.4f} | {dt:.1f}s",
                    flush=True,
                )

            if step % args.sample_every == 0 or step == args.steps:
                if is_ddp:
                    dist.barrier()
                if is_main:
                    s_st = sample_and_eval_dual(
                        raw_policy, sig_proc, sig_model, val_rows, img_store, args.svg2drawing, out_dir, step, device, amp_dtype
                    )
                    rec = {
                        "step": step,
                        "mean_reward": round(m_r, 4),
                        "mean_real": round(m_real, 4),
                        "disc_acc": round(last_d_acc, 3),
                        "mean_kl": round(m_kl, 4),
                        **s_st,
                    }
                    print(f"EVAL step {step}/{args.steps} | {json.dumps(rec)}", flush=True)
                    with open(metrics_path, "a") as mf:
                        mf.write(json.dumps(rec) + "\n")

                    sc = float(s_st.get("plan_recon_cos", 0.0)) + 0.02 * float(s_st.get("plan_psnr", 0.0))
                    if sc > best_score:
                        best_score = sc
                        tmp_b = out_dir / "checkpoint_grpo_best.pt.tmp"
                        torch.save({"step": step, "cfg": asdict(cfg), "model": raw_policy.state_dict()}, tmp_b)
                        tmp_b.rename(out_dir / "checkpoint_grpo_best.pt")

                    tmp_l = out_dir / "checkpoint_grpo_latest.pt.tmp"
                    torch.save({
                        "step": step,
                        "best_score": best_score,
                        "cfg": asdict(cfg),
                        "model": raw_policy.state_dict(),
                        "opt_pol": opt_pol.state_dict(),
                        "disc": raw_disc.state_dict(),
                        "opt_disc": opt_disc.state_dict(),
                    }, tmp_l)
                    tmp_l.rename(ckpt_latest)
                if is_ddp:
                    dist.barrier()

        if is_ddp:
            dist.barrier()
            dist.destroy_process_group()
        if is_main:
            (out_dir / "COMPLETE").touch()
            print(f"Dual-Mode v3 GRPO COMPLETE: {out_dir}", flush=True)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
