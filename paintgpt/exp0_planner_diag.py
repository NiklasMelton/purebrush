"""
Exp 0 — Zero-Cost Stage-1 Planner P Diagnostics & Synchronized Latency Benchmark.

Runs strictly on the existing clean_v1 40k 68M Planner P + T + A.dec (zero training):
  1. Synchronized GPU and warm CPU Stage-1 timing (T, P, A.dec).
  2. CFG & Euler step sweep on unseen minimal-pair prompts:
     (cfg=3.0/4.5/7.0/9.0 at 20 steps, plus cfg=4.5/7.0 at 50 steps).
  3. Multi-seed grid (4 seeds) at cfg=6.5, steps=30 on 8 representative prompts.
  4. In-distribution training-caption test on 16 frequent-noun training artworks
     (cat, boat, sailboat, house, church, dog, horse, tree) showing:
     [Original | AE Recon | P(medium train cap) | P(detailed train cap)]
     to separate underfitting from conditioning/generalization failure.
  5. Saves generated 256x256 plans to <out_dir>/plans/ for Exp 1 vectorizer evaluation.
"""
import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.latent_ae import LatentAE, LatentAEConfig  # noqa: E402
from paintgpt.planner_dit import PlannerDiT, PlannerDiTConfig  # noqa: E402
from paintgpt.text_encoder import PaintGPTTextEncoder, TextEncoderConfig  # noqa: E402
from paintgpt.train_text_encoder import encode_text_bpe  # noqa: E402


def tensor_to_pil(t):
    arr = ((t.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().numpy()
    return Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")


def load_stage1(planner_ckpt, ae_ckpt, bpe_path, device, dtype):
    p_ck = torch.load(planner_ckpt, map_location="cpu", weights_only=False)
    ae_ck = torch.load(ae_ckpt, map_location="cpu", weights_only=False)

    T_mod = PaintGPTTextEncoder(TextEncoderConfig(**p_ck["text_cfg"]))
    T_mod.load_state_dict(p_ck["text_encoder"])
    P_mod = PlannerDiT(PlannerDiTConfig(**p_ck["planner_cfg"]))
    P_mod.load_state_dict(p_ck["ema_planner"])

    ae_mod = LatentAE(LatentAEConfig(**ae_ck["cfg"]))
    ae_mod.load_state_dict(ae_ck["model"])

    T_mod = T_mod.to(device=device, dtype=dtype).eval()
    P_mod = P_mod.to(device=device, dtype=dtype).eval()
    ae_mod = ae_mod.to(device=device, dtype=dtype).eval()

    tok = Tokenizer.from_file(bpe_path)
    zm = float(p_ck.get("latent_mean", 0.0))
    zs = float(p_ck.get("latent_std", 1.0))
    return tok, T_mod, P_mod, ae_mod, zm, zs


@torch.inference_mode()
def sample_batch(prompts, tok, T_mod, P_mod, ae_dec, zm, zs, device, dtype, steps=20, cfg=4.5, seed=2026):
    n = len(prompts)
    all_p = list(prompts) + [""] * n
    ids_l, m_l = [], []
    for p in all_p:
        ids, m = encode_text_bpe(tok, p, max_len=T_mod.cfg.max_seq_len)
        ids_l.append(ids)
        m_l.append(m)
    ids_t = torch.tensor(ids_l, dtype=torch.long, device=device)
    m_t = torch.tensor(m_l, dtype=torch.bool, device=device)

    seq, pool = T_mod(ids_t, m_t)
    gen = torch.Generator(device=device).manual_seed(seed)
    z = P_mod.sample_euler(
        seq[:n], pool[:n], m_t[:n],
        seq[n:], pool[n:], m_t[n:],
        steps=steps, cfg_scale=cfg, generator=gen,
    )
    imgs = ae_dec((z * zs + zm).to(dtype)).clamp(-1.0, 1.0)
    return [tensor_to_pil(imgs[i]) for i in range(n)]


@torch.inference_mode()
def time_stage1_one(prompt, tok, T_mod, P_mod, ae_dec, zm, zs, device, dtype, steps=20, cfg=4.5, seed=2026):
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    _sync()
    t0 = time.perf_counter()
    ids_c, m_c = encode_text_bpe(tok, prompt, max_len=T_mod.cfg.max_seq_len)
    ids_u, m_u = encode_text_bpe(tok, "", max_len=T_mod.cfg.max_seq_len)
    ids_t = torch.tensor([ids_c, ids_u], dtype=torch.long, device=device)
    m_t = torch.tensor([m_c, m_u], dtype=torch.bool, device=device)
    seq, pool = T_mod(ids_t, m_t)
    _sync()
    t1 = time.perf_counter()

    gen = torch.Generator(device=device).manual_seed(seed)
    z = P_mod.sample_euler(
        seq[0:1], pool[0:1], m_t[0:1],
        seq[1:2], pool[1:2], m_t[1:2],
        steps=steps, cfg_scale=cfg, generator=gen,
    )
    _sync()
    t2 = time.perf_counter()

    img = ae_dec((z * zs + zm).to(dtype)).clamp(-1.0, 1.0)
    _sync()
    t3 = time.perf_counter()
    return tensor_to_pil(img[0]), {
        "T_ms": round((t1 - t0) * 1000.0, 2),
        "P_ms": round((t2 - t1) * 1000.0, 2),
        "A_dec_ms": round((t3 - t2) * 1000.0, 2),
        "stage1_total_ms": round((t3 - t0) * 1000.0, 2),
    }


def make_grid(rows_imgs, row_labels, col_labels, out_jpg, tile=160, pad=6, lbl_h=20, left_w=130):
    nrows = len(rows_imgs)
    ncols = len(col_labels)
    w = left_w + ncols * (tile + pad) + pad
    h = lbl_h + nrows * (tile + pad) + pad
    sheet = Image.new("RGB", (w, h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for c, cl in enumerate(col_labels):
        draw.text((left_w + pad + c * (tile + pad) + 4, 4), cl[:24], fill=(235, 235, 240))
    for r in range(nrows):
        y0 = lbl_h + pad + r * (tile + pad)
        draw.text((6, y0 + 6), row_labels[r][:20], fill=(220, 220, 230))
        if len(row_labels[r]) > 20:
            draw.text((6, y0 + 22), row_labels[r][20:40], fill=(180, 180, 195))
        for c, im in enumerate(rows_imgs[r]):
            x0 = left_w + pad + c * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0))
    sheet.save(out_jpg, format="JPEG", quality=86, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner-ckpt", required=True)
    ap.add_argument("--ae-ckpt", required=True)
    ap.add_argument("--bpe-path", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cpu-threads", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plans_dir = out_dir / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_volta = (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    dtype = torch.float16 if (dev.type == "cuda" and is_volta) else (torch.bfloat16 if dev.type == "cuda" else torch.float32)

    tok, T_m, P_m, ae_m, zm, zs = load_stage1(args.planner_ckpt, args.ae_ckpt, args.bpe_path, dev, dtype)
    mp = json.loads(Path(args.minimal_pairs).read_text())

    # 1. Synchronized GPU Stage-1 timing
    print("step 1/5 | Measuring synchronized GPU Stage-1 timing...", flush=True)
    _, _ = time_stage1_one("A sailboat on a blue lake.", tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=20, cfg=4.5)
    gpu_timings = []
    for pair in mp["pairs"][:5]:
        _, tm = time_stage1_one(pair["a"]["prompt"], tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=20, cfg=4.5)
        gpu_timings.append(tm)
    gpu_mean = {k: round(float(np.mean([x[k] for x in gpu_timings])), 2) for k in gpu_timings[0]}

    # 2. CFG & Step Sweep on 8 representative minimal-pair prompts
    print("step 2/5 | Running CFG & step sweep on unseen minimal pairs...", flush=True)
    sweep_cfgs = [(3.0, 20), (4.5, 20), (7.0, 20), (9.0, 20), (4.5, 50), (7.0, 50)]
    rep_prompts = []
    rep_labels = []
    for p in mp["pairs"][:4]:
        for side in ("a", "b"):
            rep_prompts.append(p[side]["prompt"])
            rep_labels.append(p[side]["slug"])
    sweep_cols = [[] for _ in range(len(rep_prompts))]
    for cfg_v, st_v in sweep_cfgs:
        imgs = sample_batch(rep_prompts, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=st_v, cfg=cfg_v, seed=2026)
        for i, im in enumerate(imgs):
            sweep_cols[i].append(im)
    make_grid(
        sweep_cols, rep_labels,
        [f"cfg={c} st={s}" for c, s in sweep_cfgs],
        out_dir / "exp0_cfg_step_sweep.jpg", tile=160,
    )

    # 3. Multi-seed grid (4 seeds) at cfg=6.5, steps=30
    print("step 3/5 | Running 4-seed grid at cfg=6.5, steps=30...", flush=True)
    seeds = [101, 202, 303, 404]
    seed_cols = [[] for _ in range(len(rep_prompts))]
    for sd in seeds:
        imgs = sample_batch(rep_prompts, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=30, cfg=6.5, seed=sd)
        for i, im in enumerate(imgs):
            seed_cols[i].append(im)
    make_grid(
        seed_cols, rep_labels,
        [f"seed={sd}" for sd in seeds],
        out_dir / "exp0_multiseed_grid.jpg", tile=176,
    )

    # Also save all 24 minimal-pair plans (default cfg=4.5, steps=20) for Exp 1
    all_mp_prompts = [p[s]["prompt"] for p in mp["pairs"] for s in ("a", "b")]
    all_mp_slugs = [p[s]["slug"] for p in mp["pairs"] for s in ("a", "b")]
    mp_plans = sample_batch(all_mp_prompts, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=20, cfg=4.5, seed=2026)
    for slug, im in zip(all_mp_slugs, mp_plans):
        im.save(plans_dir / f"mp_{slug}.png")

    # 4. In-distribution training-caption test on 16 frequent-noun training artworks
    print("step 4/5 | Running in-distribution training-caption test...", flush=True)
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    train_ids = {str(r) for r, sp in zip(stbl["id"].to_pylist(), stbl["split"].to_pylist()) if sp == "train"}
    idx_tbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx = {str(r): (int(o), int(l)) for r, o, l in zip(idx_tbl["id"].to_pylist(), idx_tbl["offset"].to_pylist(), idx_tbl["length"].to_pylist())}

    target_nouns = ["cat", "boat", "sailboat", "house", "church", "dog", "horse", "tree"]
    found = {n: [] for n in target_nouns}
    patterns = {n: re.compile(rf"\b{n}\b", re.IGNORECASE) for n in target_nouns}

    pf = pq.ParquetFile(args.train_parquet)
    for rg in range(pf.num_row_groups):
        if all(len(v) >= 2 for v in found.values()):
            break
        tbl = pf.read_row_group(rg, columns=["id", "caption_medium", "caption_detailed"])
        ids_col = tbl["id"].to_pylist()
        cm_col = tbl["caption_medium"].to_pylist()
        cd_col = tbl["caption_detailed"].to_pylist()
        for rid, cm, cd in zip(ids_col, cm_col, cd_col):
            srid = str(rid)
            if srid not in train_ids or srid not in img_idx or not cm or not cd:
                continue
            for n in target_nouns:
                if len(found[n]) < 2 and patterns[n].search(cm):
                    found[n].append((n, srid, cm, cd))
                    break

    fd = os.open(args.img_bin, os.O_RDONLY)
    indist_items = []
    for n in target_nouns:
        indist_items.extend(found[n])

    orig_pils, ae_pils, med_caps, det_caps, row_lbls = [], [], [], [], []
    for n, rid, cm, cd in indist_items:
        off, ln = img_idx[rid]
        raw = os.pread(fd, ln, off)
        im = Image.open(io.BytesIO(raw)).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        orig_pils.append(im)
        arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
        t_in = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device=dev, dtype=dtype)
        with torch.inference_mode():
            _, z_m, _ = ae_m.encode(t_in, sample=False)
            rec = ae_m.decode(z_m).clamp(-1.0, 1.0)
        ae_pils.append(tensor_to_pil(rec[0]))
        med_caps.append(cm)
        det_caps.append(cd)
        row_lbls.append(f"[{n}] {cm[:32]}")
    os.close(fd)

    p_med_45 = sample_batch(med_caps, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=20, cfg=4.5, seed=2026)
    p_det_45 = sample_batch(det_caps, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=20, cfg=4.5, seed=2026)
    p_det_70 = sample_batch(det_caps, tok, T_m, P_m, ae_m.decoder, zm, zs, dev, dtype, steps=30, cfg=7.0, seed=2026)

    for i, im in enumerate(p_det_45):
        im.save(plans_dir / f"indist_{i:02d}.png")

    indist_rows = [[orig_pils[i], ae_pils[i], p_med_45[i], p_det_45[i], p_det_70[i]] for i in range(len(indist_items))]
    make_grid(
        indist_rows, row_lbls,
        ["Original (train)", "AE Recon", "P(med) cfg=4.5", "P(det) cfg=4.5", "P(det) cfg=7.0 st=30"],
        out_dir / "exp0_indist_train_captions.jpg", tile=160, left_w=160,
    )

    # 5. Warm CPU Stage-1 timing
    print("step 5/5 | Measuring warm CPU Stage-1 timing...", flush=True)
    del T_m, P_m, ae_m
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    torch.set_num_threads(args.cpu_threads)
    tok_c, Tc, Pc, aec, zm, zs = load_stage1(args.planner_ckpt, args.ae_ckpt, args.bpe_path, torch.device("cpu"), torch.float32)
    _, _ = time_stage1_one("Warmup prompt.", tok_c, Tc, Pc, aec.decoder, zm, zs, torch.device("cpu"), torch.float32, steps=20, cfg=4.5)
    _, cpu_tm = time_stage1_one(mp["pairs"][0]["a"]["prompt"], tok_c, Tc, Pc, aec.decoder, zm, zs, torch.device("cpu"), torch.float32, steps=20, cfg=4.5)

    report = {
        "gpu_stage1_synced_mean": gpu_mean,
        "cpu_stage1_warm": cpu_tm,
        "n_indist_samples": len(indist_items),
        "n_plans_saved": len(mp_plans) + len(p_det_45),
        "sheets": {
            "cfg_step_sweep": str(out_dir / "exp0_cfg_step_sweep.jpg"),
            "multiseed_grid": str(out_dir / "exp0_multiseed_grid.jpg"),
            "indist_train_captions": str(out_dir / "exp0_indist_train_captions.jpg"),
        },
    }
    (out_dir / "exp0_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
