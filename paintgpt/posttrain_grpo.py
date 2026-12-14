"""
PaintGPT Post-Training: Original-Artwork Visual Discriminator + SigLIP 2 Prompt-Alignment GRPO.
  - Discriminator D(x) operates on frozen SigLIP 2 vision features (spectral-normed MLP) trained with:
      Positives = ORIGINAL 400x400 real paintings/sketches/illustrations (NOT v4 drawing.js renders!)
      Negatives = PaintGPT rendered rollouts (with rolling replay buffer, updated online).
  - GRPO (critic-free group-relative policy gradient) samples G rollouts per prompt, renders via
    persistent Node svg2drawing.mjs workers (~10ms/img), and optimizes:
      R = w_align * cos_SigLIP2(render, prompt) + w_real * D_real(render) - beta_kl * KL(pi || pi_ref).
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402
from paintgpt.tokenizer import BOS, EOS, PAD, decode_tokens  # noqa: E402
from paintgpt.train import EVAL_PROMPTS, encode_texts, sample_and_eval  # noqa: E402


class OriginalArtDiscriminator(nn.Module):
    """Spectral-normed semantic discriminator over frozen SigLIP 2 vision embeddings (1152-d)."""

    def __init__(self, dim=1152, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(dim, hidden)),
            nn.SiLU(),
            nn.Dropout(0.15),
            spectral_norm(nn.Linear(hidden, hidden // 2)),
            nn.SiLU(),
            spectral_norm(nn.Linear(hidden // 2, 1)),
        )

    def forward(self, img_feats):
        return self.net(img_feats).squeeze(-1)


class RenderPool:
    """Pool of persistent Node svg2drawing.mjs --render-worker subprocesses."""

    def __init__(self, svg2drawing_mjs, n_workers=4):
        self.svg2drawing_mjs = str(svg2drawing_mjs)
        self.procs = []
        for _ in range(n_workers):
            self.procs.append(
                subprocess.Popen(
                    ["node", self.svg2drawing_mjs, "--render-worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            )

    def render_docs(self, docs, tmp_dir):
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        n_w = len(self.procs)
        out_paths = [tmp_dir / f"r_{i}.png" for i in range(len(docs))]
        # Dispatch round-robin asynchronously, then collect
        for i, (doc, p) in enumerate(zip(docs, out_paths)):
            proc = self.procs[i % n_w]
            proc.stdin.write(json.dumps({"doc": doc, "out_png": str(p)}) + "\n")
        for proc in self.procs:
            proc.stdin.flush()
        imgs = []
        for i, p in enumerate(out_paths):
            proc = self.procs[i % n_w]
            resp = json.loads(proc.stdout.readline())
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


@torch.inference_mode()
def encode_images_siglip(sig_proc, sig_model, pil_imgs, device, bs=64):
    feats_all = []
    for i in range(0, len(pil_imgs), bs):
        chunk = pil_imgs[i : i + bs]
        inp = sig_proc(images=chunk, return_tensors="pt").to(device)
        f = sig_model.get_image_features(pixel_values=inp["pixel_values"].float())
        if not torch.is_tensor(f):
            f = f.pooler_output
        f = f.float()
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        feats_all.append(f)
    return torch.cat(feats_all, dim=0)


@torch.inference_mode()
def precompute_real_artwork_features(orig_parquet_globs, sig_proc, sig_model, device, max_real=8000):
    """Extract SigLIP 2 vision features from ORIGINAL 400x400 real artworks (positives for D)."""
    paths = []
    for g in orig_parquet_globs:
        p = Path(g)
        if p.is_file():
            paths.append(p)
        else:
            paths.extend(sorted(Path("/").glob(g.lstrip("/"))))
    rng = np.random.default_rng(42)
    rng.shuffle(paths)
    feats_list = []
    loaded = 0
    for p in paths:
        if loaded >= max_real:
            break
        try:
            tbl = pq.read_table(p, columns=["image_png"])
        except Exception:
            continue
        pngs = tbl["image_png"].to_pylist()
        need = min(len(pngs), max_real - loaded)
        idxs = rng.choice(len(pngs), size=need, replace=False) if need < len(pngs) else range(len(pngs))
        imgs = [Image.open(io.BytesIO(pngs[k])).convert("RGB") for k in idxs]
        f = encode_images_siglip(sig_proc, sig_model, imgs, device, bs=64)
        feats_list.append(f.cpu())
        loaded += len(imgs)
    assert feats_list, f"No original artwork parquets found matching {orig_parquet_globs}"
    all_f = torch.cat(feats_list, dim=0)
    print(f"Precomputed {len(all_f)} ORIGINAL real-artwork SigLIP 2 features for Discriminator", flush=True)
    return all_f


def sequence_logprobs(model, seqs, text_feats, text_mask, amp_dtype):
    """Compute per-token log-probabilities for generated sequences (B, T) excluding PAD."""
    inp = seqs[:, :-1]
    tgt = seqs[:, 1:]
    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        logits, _ = model(inp, text_feats, text_mask=text_mask, targets=None)
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    mask = (tgt != PAD).float()
    return tok_logp, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--prompt-parquet", required=True, help="Comma-separated train parquets for prompts")
    ap.add_argument("--orig-art-globs", required=True, help="Comma-separated globs of input shards with original image_png")
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", default="/tmp/paintgpt_grpo")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--disc-lr", type=float, default=3e-4)
    ap.add_argument("--w-align", type=float, default=1.0)
    ap.add_argument("--w-real", type=float, default=0.6)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--cfg-scale", type=float, default=2.2)
    ap.add_argument("--sample-every", type=int, default=100)
    ap.add_argument("--max-real-feats", type=int, default=6000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    amp_dtype = torch.float16 if is_volta else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and is_volta))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen SigLIP 2
    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in sig_model.parameters():
        p.requires_grad_(False)
    text_encoder = sig_model.text_model

    # Load base SFT checkpoint into policy + frozen reference
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    cfg = PaintGPTConfig(**ck["cfg"])
    policy = PaintGPT(cfg).to(device)
    policy.load_state_dict(ck["model"])
    ref_model = PaintGPT(cfg).to(device).eval()
    ref_model.load_state_dict(ck["model"])
    for p in ref_model.parameters():
        p.requires_grad_(False)
    print(f"Loaded policy from {args.init_ckpt} (step={ck.get('step')}) params={sum(p.numel() for p in policy.parameters())/1e6:.2f}M", flush=True)

    # Load prompt pool (training short/medium captions + Bird World eval prompts)
    prompt_pool = []
    for p in [x.strip() for x in args.prompt_parquet.split(",") if x.strip()]:
        tbl = pq.read_table(p, columns=["caption_short", "caption_medium"])
        prompt_pool.extend(tbl["caption_short"].to_pylist())
        prompt_pool.extend(tbl["caption_medium"].to_pylist())
    rng = np.random.default_rng(2026)
    print(f"Prompt pool size: {len(prompt_pool)}", flush=True)

    # Precompute ORIGINAL real-artwork SigLIP 2 features for Discriminator
    orig_globs = [x.strip() for x in args.orig_art_globs.split(",") if x.strip()]
    real_feats_cpu = precompute_real_artwork_features(orig_globs, sig_proc, sig_model, device, max_real=args.max_real_feats)

    disc = OriginalArtDiscriminator(dim=real_feats_cpu.shape[-1], hidden=512).to(device)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=1e-2)
    opt_p = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    fake_buffer = deque(maxlen=4096)
    render_pool = RenderPool(args.svg2drawing, n_workers=4)
    metrics_path = out_dir / "grpo_metrics.jsonl"
    best_eval_cos = -1.0

    def train_disc_steps(n_steps=10, bs=64):
        if len(fake_buffer) < bs:
            return 0.0
        disc.train()
        fake_all = torch.stack(list(fake_buffer), dim=0)
        losses = []
        for _ in range(n_steps):
            r_idx = torch.randint(0, len(real_feats_cpu), (bs,))
            f_idx = torch.randint(0, len(fake_all), (bs,))
            r_f = real_feats_cpu[r_idx].to(device)
            f_f = fake_all[f_idx].to(device)
            # Mild Gaussian noise prevents sharp margin collapse on embedding space
            r_f = F.normalize(r_f + 0.015 * torch.randn_like(r_f), dim=-1)
            f_f = F.normalize(f_f + 0.015 * torch.randn_like(f_f), dim=-1)
            opt_d.zero_grad(set_to_none=True)
            l_real = F.binary_cross_entropy_with_logits(disc(r_f), torch.full((bs,), 0.9, device=device))
            l_fake = F.binary_cross_entropy_with_logits(disc(f_f), torch.full((bs,), 0.1, device=device))
            loss_d = 0.5 * (l_real + l_fake)
            loss_d.backward()
            opt_d.step()
            losses.append(float(loss_d.item()))
        disc.eval()
        return float(np.mean(losses))

    try:
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            P, G = args.prompts_per_step, args.group_size
            prompts = [prompt_pool[int(rng.integers(0, len(prompt_pool)))] for _ in range(P)]
            rep_prompts = [p for p in prompts for _ in range(G)]

            t_feats, t_mask = encode_texts(sig_proc, text_encoder, rep_prompts, device)
            u_feats, u_mask = encode_texts(sig_proc, text_encoder, [""] * len(rep_prompts), device)

            # 1. Sample G rollouts per prompt
            policy.eval()
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                seqs = policy.generate(
                    t_feats, t_mask,
                    uncond_feats=u_feats, uncond_mask=u_mask,
                    max_new_tokens=min(2200, cfg.max_seq_len - 16),
                    temperature=0.90,
                    top_p=0.92,
                    cfg_scale=args.cfg_scale,
                    use_grammar=True,
                )

            # 2. Render all P*G rollouts via persistent Node workers
            docs = [decode_tokens(s.cpu().numpy().tolist()) for s in seqs]
            imgs = render_pool.render_docs(docs, args.tmp_dir)

            # 3. Compute SigLIP 2 image features + prompt alignment + Original-Art Discriminator reward
            img_f = encode_images_siglip(sig_proc, sig_model, imgs, device, bs=32)  # (P*G, 1152)
            for row_f in img_f.detach().cpu():
                fake_buffer.append(row_f)

            # Update discriminator online (longer warm-up on early steps)
            d_loss = train_disc_steps(n_steps=40 if step <= 5 else 8, bs=min(64, len(fake_buffer)))

            with torch.inference_mode():
                tx_in = sig_proc(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
                tx_f = sig_model.get_text_features(input_ids=tx_in["input_ids"])
                if not torch.is_tensor(tx_f):
                    tx_f = tx_f.pooler_output
                tx_f = F.normalize(tx_f.float(), dim=-1)  # (P, 1152)
                r_align = (img_f.view(P, G, -1) * tx_f.unsqueeze(1)).sum(dim=-1)  # (P, G)
                r_real = torch.tanh(disc(img_f).view(P, G) * 0.5)  # smooth [-1, 1] realism score
                rewards = args.w_align * r_align + args.w_real * r_real  # (P, G)
                adv = (rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, keepdim=True) + 1e-4)
                adv_flat = adv.reshape(-1).clamp(-3.0, 3.0)  # (P*G,)

                ref_logp, tok_mask = sequence_logprobs(ref_model, seqs, t_feats, t_mask, amp_dtype)

            # Convert inference-mode tensors to normal tensors before autograd backward
            seqs = seqs.clone()
            t_feats = t_feats.clone()
            t_mask = t_mask.clone()
            adv_flat = adv_flat.clone()
            ref_logp = ref_logp.clone()

            # 4. GRPO policy update (micro-batched over rollouts to keep VRAM light)
            policy.train()
            opt_p.zero_grad(set_to_none=True)
            mb = 6
            total_kl = 0.0
            total_pg = 0.0
            n_chunks = math.ceil(seqs.shape[0] / mb)
            for b0 in range(0, seqs.shape[0], mb):
                b1 = min(seqs.shape[0], b0 + mb)
                pol_logp, m = sequence_logprobs(policy, seqs[b0:b1], t_feats[b0:b1], t_mask[b0:b1], amp_dtype)
                r_lp = ref_logp[b0:b1]
                # Exact per-token KL(pi || pi_ref) surrogate + REINFORCE/GRPO objective
                kl = (pol_logp - r_lp) * m
                # Average over valid tokens per sequence
                tok_cnt = m.sum(dim=1).clamp_min(1.0)
                seq_lp = (pol_logp * m).sum(dim=1) / tok_cnt
                seq_kl = kl.sum(dim=1) / tok_cnt
                pg_loss = -(adv_flat[b0:b1] * seq_lp).mean()
                kl_loss = args.beta_kl * seq_kl.pow(2).mean()
                loss = (pg_loss + kl_loss) / n_chunks
                scaler.scale(loss).backward()
                total_pg += float(pg_loss.item()) / n_chunks
                total_kl += float(seq_kl.abs().mean().item()) / n_chunks

            scaler.unscale_(opt_p)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(opt_p)
            scaler.update()

            dt = time.perf_counter() - t0
            rec = {
                "step": step,
                "r_align": round(float(r_align.mean().item()), 4),
                "r_real": round(float(r_real.mean().item()), 4),
                "d_loss": round(d_loss, 4),
                "kl": round(total_kl, 4),
                "dt_s": round(dt, 2),
            }
            if step % 10 == 0 or step == 1:
                print(
                    f"step {step:4d}/{args.steps} | align={rec['r_align']:.4f} | real_d={rec['r_real']:+.4f} "
                    f"| d_loss={rec['d_loss']:.4f} | kl={rec['kl']:.4f} | {dt:.1f}s",
                    flush=True,
                )
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")

            if step % args.sample_every == 0 or step == args.steps:
                s_stats = sample_and_eval(policy, sig_proc, sig_model, args.svg2drawing, out_dir, step, device, amp_dtype)
                print(f"GRPO SAMPLES step {step:4d} | {json.dumps(s_stats)}", flush=True)
                tmp_ck = out_dir / "checkpoint_grpo_latest.pt.tmp"
                torch.save({"step": step, "cfg": asdict(cfg), "model": policy.state_dict(), "disc": disc.state_dict(), "stats": s_stats}, tmp_ck)
                tmp_ck.rename(out_dir / "checkpoint_grpo_latest.pt")
                if s_stats["best_siglip_cos"] > best_eval_cos:
                    best_eval_cos = s_stats["best_siglip_cos"]
                    tmp_b = out_dir / "checkpoint_grpo_best.pt.tmp"
                    torch.save({"step": step, "cfg": asdict(cfg), "model": policy.state_dict(), "disc": disc.state_dict(), "stats": s_stats}, tmp_b)
                    tmp_b.rename(out_dir / "checkpoint_grpo_best.pt")
                    print(f"NEW BEST GRPO CHECKPOINT step {step:4d} | best_siglip_cos={best_eval_cos:.4f}", flush=True)
    finally:
        render_pool.close()

    (out_dir / "COMPLETE").touch()
    print(f"PaintGPT GRPO post-training COMPLETE: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
