"""
Train Standalone From-Scratch 8k-BPE Tokenizer + Contrastive Text Encoder T (~13.8M, 6L d=384)
via symmetric InfoNCE on (orig_img256, caption) across all 3 caption granularities.

Zero pretrained models. Uses ONLY the persistent dHash-deduped training split.
Preemption-safe (requeue): atomic checkpoint_latest.pt + auto-resume.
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
from PIL import Image, ImageFile
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ImageFile.LOAD_TRUNCATED_IMAGES = True

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.text_encoder import ContrastivePretrainer, TextEncoderConfig  # noqa: E402
from paintgpt.tokenizer import apply_image_augmentation, swap_left_right_text  # noqa: E402


def train_or_load_bpe(train_parquet, split_parquet, out_tok_path, vocab_size=8192):
    out_tok_path = Path(out_tok_path)
    if out_tok_path.exists():
        return Tokenizer.from_file(str(out_tok_path))

    stbl = pq.read_table(split_parquet, columns=["id", "split"])
    train_ids = {
        str(rid)
        for rid, sp in zip(stbl.column("id").to_pylist(), stbl.column("split").to_pylist())
        if sp == "train"
    }

    def caption_iter():
        pf = pq.ParquetFile(train_parquet)
        for batch in pf.iter_batches(batch_size=8192, columns=["id", "caption_short", "caption_medium", "caption_detailed"]):
            for rid, cs, cm, cd in zip(
                batch.column("id").to_pylist(),
                batch.column("caption_short").to_pylist(),
                batch.column("caption_medium").to_pylist(),
                batch.column("caption_detailed").to_pylist(),
            ):
                if str(rid) in train_ids:
                    if cs:
                        yield cs
                    if cm:
                        yield cm
                    if cd:
                        yield cd

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tok.train_from_iterator(caption_iter(), trainer=trainer)
    out_tok_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_tok_path) + ".tmp"
    tok.save(tmp)
    os.replace(tmp, out_tok_path)
    return tok


def encode_text_bpe(tok, text, max_len=64):
    enc = tok.encode(text or "")
    ids = [1] + enc.ids[: max_len - 2] + [2]
    mask = [1] * len(ids)
    if len(ids) < max_len:
        pad_n = max_len - len(ids)
        ids.extend([0] * pad_n)
        mask.extend([0] * pad_n)
    return ids, mask


class ContrastiveDataset(Dataset):
    def __init__(self, rows, img_bin, img_idx_map, tok, max_len=64, augment=True):
        self.rows = rows
        self.img_bin = str(img_bin)
        self.img_idx_map = img_idx_map
        self.tok = tok
        self.max_len = max_len
        self.augment = augment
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
            u = float(rng.random())
            cap = cs if u < 0.30 else (cm if u < 0.65 else cd)
            do_flip = bool(rng.random() < 0.5)
            if do_flip:
                cap = swap_left_right_text(cap)
            aug = {
                "do_flip": do_flip,
                "do_col": bool(rng.random() < 0.35),
                "dh": float(rng.uniform(-0.025, 0.025)),
                "ds": float(rng.uniform(0.90, 1.10)),
                "dv": float(rng.uniform(0.92, 1.08)),
            }
            im = apply_image_augmentation(im, aug)
        else:
            cap = cm

        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        img_t = torch.from_numpy(arr.transpose(2, 0, 1).copy())
        ids, mask = encode_text_bpe(self.tok, cap, max_len=self.max_len)
        return img_t, torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)


def gather_features(emb, ddp):
    if not ddp:
        return emb
    world = dist.get_world_size()
    rank = dist.get_rank()
    backend = dist.get_backend()
    if backend == "gloo":
        emb_cpu = emb.detach().cpu().contiguous()
        gathered_cpu = [torch.zeros_like(emb_cpu) for _ in range(world)]
        dist.all_gather(gathered_cpu, emb_cpu)
        gathered = [g.to(emb.device, non_blocking=True) for g in gathered_cpu]
    else:
        gathered = [torch.zeros_like(emb) for _ in range(world)]
        dist.all_gather(gathered, emb)
    gathered[rank] = emb  # preserve gradients on local shard
    return torch.cat(gathered, dim=0)


def infonce_loss(v_emb, t_emb, scale, ddp=False):
    all_v = gather_features(v_emb, ddp)
    all_t = gather_features(t_emb, ddp)
    logits = scale * (all_v @ all_t.t())
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


@torch.inference_mode()
def evaluate_retrieval(model, val_loader, device, amp_dtype, max_items=1024):
    model.eval()
    vs, ts = [], []
    got = 0
    for imgs, ids, mask in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            v_e, t_e, _ = model(imgs, ids, mask)
        vs.append(v_e.float().cpu())
        ts.append(t_e.float().cpu())
        got += imgs.shape[0]
        if got >= max_items:
            break
    V = torch.cat(vs, dim=0)[:max_items]
    T = torch.cat(ts, dim=0)[:max_items]
    sims = V @ T.t()
    n = sims.shape[0]
    targets = torch.arange(n)

    def recall_at(mat, k):
        topk = mat.topk(k, dim=1).indices
        return float((topk == targets.unsqueeze(1)).any(dim=1).float().mean().item())

    return {
        "n_val": n,
        "i2t_r1": recall_at(sims, 1),
        "i2t_r5": recall_at(sims, 5),
        "i2t_r10": recall_at(sims, 10),
        "t2i_r1": recall_at(sims.t(), 1),
        "t2i_r5": recall_at(sims.t(), 5),
        "t2i_r10": recall_at(sims.t(), 10),
        "diag_cos": float(sims.diag().mean().item()),
    }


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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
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
    tok_path = out_dir / "bpe_8k.json"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print("Training/loading 8k BPE tokenizer on train split captions...", flush=True)
        train_or_load_bpe(args.train_parquet, args.split_parquet, tok_path, vocab_size=args.vocab_size)
    if ddp:
        dist.barrier()
    tok = Tokenizer.from_file(str(tok_path))

    # Load split + image index
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    split_map = {str(rid): sp for rid, sp in zip(stbl.column("id").to_pylist(), stbl.column("split").to_pylist())}
    itbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx_map = {
        str(rid): (int(o), int(l))
        for rid, o, l in zip(
            itbl.column("id").to_pylist(),
            itbl.column("offset").to_pylist(),
            itbl.column("length").to_pylist(),
        )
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

    train_ds = ContrastiveDataset(train_rows, args.img_bin, img_idx_map, tok, max_len=args.max_len, augment=True)
    val_ds = ContrastiveDataset(val_rows, args.img_bin, img_idx_map, tok, max_len=args.max_len, augment=False)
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
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    cfg = TextEncoderConfig(vocab_size=args.vocab_size, max_seq_len=args.max_len)
    model = ContrastivePretrainer(cfg).to(device)
    if rank == 0:
        t_m = sum(p.numel() for p in model.text_encoder.parameters()) / 1e6
        v_m = sum(p.numel() for p in model.vision_encoder.parameters()) / 1e6
        print(
            f"TextEncoder T={t_m:.2f}M (deployed) + VisionTower={v_m:.2f}M (train-only) "
            f"| train={len(train_ds):,} val={len(val_ds):,} | global_bs={args.batch_size*world_size}",
            flush=True,
        )

    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.05)
    use_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    step = 0
    best_r5 = -1.0
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        best_r5 = float(ck.get("best_r5", -1.0))
        if rank == 0:
            print(f"Resumed Contrastive T from step {step} (best_r5={best_r5:.4f})", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * float(s + 1) / float(max(1, args.warmup))
        prog = float(s - args.warmup) / float(max(1, args.steps - args.warmup))
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    t0 = time.perf_counter()
    epoch = 0
    model.train()
    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for imgs, ids, mask in train_loader:
            if step >= args.steps:
                break
            lr = lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr

            imgs = imgs.to(device, non_blocking=True)
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                v_e, t_e, scale = model(imgs, ids, mask)
                loss = infonce_loss(v_e, t_e, scale, ddp=ddp)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

            if rank == 0 and (step % 100 == 0 or step == 1):
                print(
                    f"step {step}/{args.steps} | infonce={loss.item():.4f} temp={scale.item():.2f} "
                    f"lr={lr:.2e} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                atomic_save(
                    {
                        "cfg": asdict(cfg),
                        "model": raw_model.state_dict(),
                        "text_encoder": raw_model.text_encoder.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "best_r5": best_r5,
                    },
                    ckpt_latest,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if rank == 0:
                    metrics = evaluate_retrieval(raw_model, val_loader, device, amp_dtype)
                    r5_avg = 0.5 * (metrics["i2t_r5"] + metrics["t2i_r5"])
                    print(
                        f"step {step}/{args.steps} | VAL i2t R@1={metrics['i2t_r1']:.3f} R@5={metrics['i2t_r5']:.3f} "
                        f"| t2i R@1={metrics['t2i_r1']:.3f} R@5={metrics['t2i_r5']:.3f} | cos={metrics['diag_cos']:.3f}",
                        flush=True,
                    )
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, **metrics}, indent=2))
                    if r5_avg > best_r5:
                        best_r5 = r5_avg
                        atomic_save(
                            {
                                "cfg": asdict(cfg),
                                "text_encoder": raw_model.text_encoder.state_dict(),
                                "step": step,
                                "metrics": metrics,
                            },
                            out_dir / "text_encoder_best.pt",
                        )
                    model.train()
                if ddp:
                    dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
