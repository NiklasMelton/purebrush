"""
Train Pilot PaintGPT (~58M params) on paintgpt_wikiart_v1_train.parquet (11,602 paintings).
  - Token-level frozen SigLIP 2 text encoder conditioning via Cross-Attention (10% CFG dropout)
  - On-the-fly geometric (flip, zoom/shift), color (HSV jitter), and multi-style caption augmentation
  - Preemption-safe checkpointing + live visual sampling on Bird World cmp1 + WikiArt prompts
"""
import argparse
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
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.tokenizer import PAD, decode_tokens, encode_drawing  # noqa: E402
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402

EVAL_PROMPTS = [
    # Exact 6 Bird World cmp1 benchmark prompts
    ("bw_sailboat", "Draw a sailboat on a lake."),
    ("bw_street", "Paint a rain-slicked city street at dusk."),
    ("bw_duck_pond", "Paint a mallard duck swimming under weeping willow branches on a quiet pond."),
    ("bw_lighthouse", "Paint a tall white lighthouse with a glowing lantern on a rocky cliff above dark ocean waves."),
    ("bw_still_life", "Paint a still life of a red clay pitcher, a sliced lemon, and purple grapes on a wooden table."),
    ("bw_cottage", "Paint a cozy wooden cottage with glowing windows and chimney smoke under a crescent moon."),
    # 6 WikiArt-style painterly prompts
    ("wa_village", "A serene village nestled in green hills under a soft impressionist sky."),
    ("wa_sunset_harbor", "A golden sunset over calm harbor water with sailboats and warm reflections."),
    ("wa_birch_autumn", "Autumn birch trees with golden yellow leaves along a quiet woodland path."),
    ("wa_vase_roses", "A still life oil painting of yellow and pink roses in a ceramic vase."),
    ("wa_stone_bridge", "An old stone arch bridge spanning a quiet river beneath sunlit mountains."),
    ("wa_snow_village", "A snowy winter village street with cottages and bare trees under overcast clouds."),
]


class PaintingDataset(Dataset):
    def __init__(self, rows, max_seq_len=2048, augment=True, cfg_drop=0.10):
        self.rows = rows
        self.max_seq_len = max_seq_len
        self.augment = augment
        self.cfg_drop = cfg_drop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        rng = np.random.default_rng() if self.augment else None
        if self.augment:
            u = float(rng.random())
            if u < self.cfg_drop:
                cap = ""
            elif u < self.cfg_drop + 0.40 * (1.0 - self.cfg_drop):
                cap = r["caption_short"]
            elif u < self.cfg_drop + 0.80 * (1.0 - self.cfg_drop):
                cap = r["caption_medium"]
            else:
                cap = r["caption_detailed"]
        else:
            cap = r["caption_medium"]

        doc = json.loads(r["drawing_json"])
        toks, cap = encode_drawing(doc, max_seq_len=self.max_seq_len, rng=rng, augment=self.augment, caption=cap)
        return toks, cap


def collate_fn(batch):
    toks_list, caps = zip(*batch)
    max_len = max(len(t) for t in toks_list)
    # Round up to multiple of 16 for tensor-core efficiency
    max_len = min(2048, ((max_len + 15) // 16) * 16)
    x = torch.full((len(batch), max_len), PAD, dtype=torch.long)
    for i, t in enumerate(toks_list):
        L = min(len(t), max_len)
        x[i, :L] = torch.tensor(t[:L], dtype=torch.long)
    return x, list(caps)


@torch.inference_mode()
def encode_texts(sig_proc, text_encoder, texts, device):
    inp = sig_proc(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    input_ids = inp["input_ids"]
    out = text_encoder(input_ids=input_ids)
    feats = out.last_hidden_state  # (B, 64, 1152)
    pad_id = sig_proc.tokenizer.pad_token_id
    if pad_id is not None:
        mask = (input_ids != pad_id)
        # Ensure at least first token is unmasked (critical for empty CFG prompt "")
        mask[:, 0] = True
    else:
        mask = torch.ones_like(input_ids, dtype=torch.bool)
    return feats, mask


@torch.inference_mode()
def sample_and_eval(model, sig_proc, sig_model, svg2drawing_mjs, out_dir, step, device, amp_dtype, best_of_n=6):
    model.eval()
    text_encoder = sig_model.text_model
    prompts = [p for _, p in EVAL_PROMPTS]
    slugs = [s for s, _ in EVAL_PROMPTS]
    P = len(prompts)

    # Repeat each prompt best_of_n times for parallel Best-of-N SigLIP 2 reranking
    rep_prompts = [p for p in prompts for _ in range(best_of_n)]
    t_feats, t_mask = encode_texts(sig_proc, text_encoder, rep_prompts, device)
    u_feats, u_mask = encode_texts(sig_proc, text_encoder, [""] * len(rep_prompts), device)

    t0 = time.perf_counter()
    all_seqs = []
    # Generate in batches of 24 to stay fast and memory-light
    gen_bs = 24
    for b0 in range(0, len(rep_prompts), gen_bs):
        b1 = min(len(rep_prompts), b0 + gen_bs)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            seq = model.generate(
                t_feats[b0:b1], t_mask[b0:b1],
                uncond_feats=u_feats[b0:b1], uncond_mask=u_mask[b0:b1],
                max_new_tokens=1950,
                temperature=0.88,
                top_p=0.92,
                cfg_scale=2.5,
                use_grammar=True,
            )
        all_seqs.extend(seq.cpu().numpy().tolist())
    gen_dt = time.perf_counter() - t0

    # Render all P * best_of_n candidates via persistent Node worker
    proc = subprocess.Popen(
        ["node", str(svg2drawing_mjs), "--render-worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    sample_dir = out_dir / f"samples_step_{step:06d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    cand_imgs, cand_docs, cand_toks = [], [], []
    try:
        for idx_c, toks in enumerate(all_seqs):
            p_i, k_i = divmod(idx_c, best_of_n)
            cand_toks.append(sum(1 for t in toks if t != PAD))
            doc = decode_tokens(toks)
            cand_docs.append(doc)
            out_png = sample_dir / f"{slugs[p_i]}_c{k_i}.png"
            proc.stdin.write(json.dumps({"doc": doc, "out_png": str(out_png)}) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"Render failed on {slugs[p_i]}_c{k_i}: {resp}")
            cand_imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)

    # Score all candidates with SigLIP 2 against their prompt
    tx_in = sig_proc(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    tx_f = sig_model.get_text_features(input_ids=tx_in["input_ids"])
    if not torch.is_tensor(tx_f):
        tx_f = tx_f.pooler_output
    tx_f = tx_f.float()
    tx_f = tx_f / tx_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # (P, D)

    im_in = sig_proc(images=cand_imgs, return_tensors="pt").to(device)
    im_f = sig_model.get_image_features(pixel_values=im_in["pixel_values"].float())
    if not torch.is_tensor(im_f):
        im_f = im_f.pooler_output
    im_f = im_f.float()
    im_f = im_f / im_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # (P*N, D)
    im_f = im_f.view(P, best_of_n, -1)
    all_sims = (im_f * tx_f.unsqueeze(1)).sum(dim=-1).cpu().numpy()  # (P, N)

    # Pick Best-of-N winner per prompt (and track single-sample mean for comparison)
    single_sims = all_sims[:, 0].tolist()
    best_imgs, best_sims, stroke_counts, tok_counts, l2_counts = [], [], [], [], []
    for p_i in range(P):
        best_k = int(np.argmax(all_sims[p_i]))
        g_idx = p_i * best_of_n + best_k
        doc = cand_docs[g_idx]
        (sample_dir / f"{slugs[p_i]}.json").write_text(json.dumps(doc))
        best_imgs.append(cand_imgs[g_idx])
        best_sims.append(float(all_sims[p_i, best_k]))
        stroke_counts.append(len(doc["strokes"]))
        tok_counts.append(cand_toks[g_idx])
        l2_counts.append(sum(1 for s in doc["strokes"] if int(s.get("layer", 0)) == 2))

    # Build 4x3 contact sheet (2 rows Bird World + 2 rows WikiArt)
    tile = 256
    cols, rows_n = 3, 4
    sheet = Image.new("RGB", (cols * tile, rows_n * (tile + 24)), (248, 248, 248))
    draw = ImageDraw.Draw(sheet)
    for idx, (slug, im, sc, l2c, tc, sim) in enumerate(zip(slugs, best_imgs, stroke_counts, l2_counts, tok_counts, best_sims)):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile, r * (tile + 24)
        sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 24))
        draw.text((x0 + 4, y0 + 5), f"{slug} | s={sc}(L2:{l2c}) tok={tc} cos={sim:.3f}", fill=(20, 20, 20))
    sheet_path = out_dir / f"samples_step_{step:06d}.png"
    sheet.save(sheet_path)

    model.train()
    return {
        "best_siglip_cos": round(float(np.mean(best_sims)), 4),
        "single_siglip_cos": round(float(np.mean(single_sims)), 4),
        "bw_siglip_cos": round(float(np.mean(best_sims[:6])), 4),
        "wa_siglip_cos": round(float(np.mean(best_sims[6:])), 4),
        "mean_strokes": round(float(np.mean(stroke_counts)), 1),
        "mean_l2_strokes": round(float(np.mean(l2_counts)), 1),
        "mean_tokens": round(float(np.mean(tok_counts)), 1),
        "gen_s_per_prompt_bo6": round(gen_dt / P, 2),
        "sheet": str(sheet_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sample-every", type=int, default=4000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--val-count", type=int, default=200)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    # DDP initialization (works seamlessly with both torchrun multi-GPU and single-GPU python)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    is_main = (rank == 0)

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    is_volta = (torch.cuda.is_available() and torch.cuda.get_device_capability(local_rank)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    amp_dtype = torch.float16 if is_volta else torch.bfloat16
    use_scaler = (torch.cuda.is_available() and is_volta)
    if is_main:
        gpu_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu"
        eff_bs = args.batch_size * args.grad_accum * world_size
        print(f"PaintGPT Training on {world_size}x {gpu_name} amp={amp_dtype} eff_batch={eff_bs}", flush=True)

    # Load dataset
    t0 = time.perf_counter()
    tbl = pq.read_table(args.parquet, columns=["id", "caption_short", "caption_medium", "caption_detailed", "drawing_json"])
    all_rows = tbl.to_pylist()
    rng_split = np.random.default_rng(1337)
    perm = rng_split.permutation(len(all_rows))
    val_rows = [all_rows[i] for i in perm[: args.val_count]]
    train_rows = [all_rows[i] for i in perm[args.val_count :]]
    if is_main:
        print(f"Loaded {len(all_rows)} paintings in {time.perf_counter()-t0:.1f}s (train={len(train_rows)}, val={len(val_rows)})", flush=True)

    train_ds = PaintingDataset(train_rows, max_seq_len=args.max_seq_len, augment=True, cfg_drop=0.10)
    val_ds = PaintingDataset(val_rows, max_seq_len=args.max_seq_len, augment=False, cfg_drop=0.0)
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True, collate_fn=collate_fn)

    # Frozen SigLIP 2 (used for token-level text conditioning + sample evaluation)
    sig_ckpt = "google/siglip2-so400m-patch14-224"
    sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
    sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in sig_model.parameters():
        p.requires_grad_(False)
    text_encoder = sig_model.text_model

    cfg = PaintGPTConfig(
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=0.10,
    )
    raw_model = PaintGPT(cfg).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(f"PaintGPT params: {n_params / 1e6:.2f}M | config={asdict(cfg)}", flush=True)

    decay_params = [p for n, p in raw_model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in raw_model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.10}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Preemption-safe resume
    start_step = 0
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        if is_main:
            print(f"Resumed from {ckpt_latest} at step {start_step}", flush=True)

    model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if is_ddp else raw_model

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    metrics_path = out_dir / "metrics.jsonl"
    best_val_loss = float("inf")
    epoch = 0
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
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
                x, caps = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                x, caps = next(train_iter)
            x = x.to(device, non_blocking=True)
            inp, tgt = x[:, :-1], x[:, 1:]
            t_feats, t_mask = encode_texts(sig_proc, text_encoder, caps, device)

            sync_ctx = model.no_sync() if (is_ddp and acc_i < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    _, loss = model(inp, t_feats, text_mask=t_mask, targets=tgt)
                    loss_scaled = loss / args.grad_accum
                scaler.scale(loss_scaled).backward()
            step_loss += float(loss.item()) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running_loss += step_loss

        if is_main and (step % 100 == 0 or step == 1):
            dt = time.perf_counter() - t_log
            avg_l = running_loss / (100 if step % 100 == 0 else 1)
            running_loss = 0.0
            t_log = time.perf_counter()
            print(f"step {step:6d}/{args.steps} | train_loss={avg_l:.4f} | lr={lr:.2e} | {dt:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            if is_ddp:
                dist.barrier()
            if is_main:
                raw_model.eval()
                val_losses = []
                with torch.inference_mode():
                    for vx, vcaps in val_loader:
                        vx = vx.to(device, non_blocking=True)
                        vf, vm = encode_texts(sig_proc, text_encoder, vcaps, device)
                        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                            _, vloss = raw_model(vx[:, :-1], vf, text_mask=vm, targets=vx[:, 1:])
                        val_losses.append(float(vloss.item()))
                v_mean = float(np.mean(val_losses))
                rec = {"step": step, "val_loss": round(v_mean, 4), "lr": round(lr, 7)}
                print(f"EVAL step {step:6d} | val_loss={v_mean:.4f}", flush=True)
                if v_mean < best_val_loss:
                    best_val_loss = v_mean
                    tmp_b = out_dir / "checkpoint_best.pt.tmp"
                    torch.save({"step": step, "val_loss": v_mean, "cfg": asdict(cfg), "model": raw_model.state_dict()}, tmp_b)
                    tmp_b.rename(out_dir / "checkpoint_best.pt")

                if step % args.sample_every == 0 or step == args.steps:
                    s_stats = sample_and_eval(raw_model, sig_proc, sig_model, args.svg2drawing, out_dir, step, device, amp_dtype)
                    rec.update(s_stats)
                    print(f"SAMPLES step {step:6d} | {json.dumps(s_stats)}", flush=True)

                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps(rec) + "\n")
                raw_model.train()
            if is_ddp:
                dist.barrier()

        if is_main and (step % args.save_every == 0 or step == args.steps):
            tmp_ck = out_dir / "checkpoint_latest.pt.tmp"
            torch.save({"step": step, "cfg": asdict(cfg), "model": raw_model.state_dict(), "opt": opt.state_dict()}, tmp_ck)
            tmp_ck.rename(ckpt_latest)

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()
    if is_main:
        (out_dir / "COMPLETE").touch()
        print(f"PaintGPT pilot training COMPLETE: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
