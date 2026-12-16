"""
Gate G0 (Matched 45M FPN-Only Painter Pilot) & Stage 2 (Full Unified 9-Ch Painter V Trainer).

Supports both architectures on identical 9-ch FPN-only [Target, Canvas, Target - Canvas] inputs:
  - `--arch stroke` (Primary): Stroke-Level Conditional AR Painter (~45M, 8L d=512 + PixelFPNStem 9ch, <=320 steps)
  - `--arch scalar` (Control): Optimized Scalar-Token AR PaintGPT (~43M, 8L d=512 + PixelFPNStem 9ch, balanced 3200 cap)

Features:
  - Persistent dHash-deduped train/val split (`dhash_split_v1.parquet`)
  - Matched subset pilot (`--max-train-rows 40000`) or full 221k Stage-2 training (`--max-train-rows 0`)
  - Optional `--ae-ckpt` for AE-reconstructed + controlled degraded plans during Stage-2 training
  - Unified Pass 1 (blank canvas) + Pass 2 (partial canvas) mixing in one checkpoint
  - Focal-polygon (small L1 bbox < 225) & L2 detail loss weighting
  - Native-render held-out PSNR across BOTH density regimes (dense Stage 1-2 vs. Stage 3) + small-L1/L2 recall
  - Volta-safe DDP (gloo + cudnn off on SM<80) + atomic preemption-safe checkpoint/resume
"""
import argparse
import io
import json
import math
import os
import subprocess
import sys
import tempfile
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
from paintgpt.latent_ae import LatentAE, LatentAEConfig  # noqa: E402
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402
from paintgpt.stroke_codec import (  # noqa: E402
    PRIM_CURVED,
    PRIM_EOS,
    PRIM_FILL_FLAT,
    PRIM_FILL_GRAD,
    doc_to_stroke_records,
    encode_drawing_balanced_lite,
    stroke_records_to_v3_tokens,
)
from paintgpt.stroke_painter import StrokePainter, StrokePainterConfig  # noqa: E402
from paintgpt.tokenizer import (  # noqa: E402
    BOS,
    COLOR_BASE,
    EOS,
    PAD,
    WEIGHT_LIST,
    apply_image_augmentation,
    decode_color_token,
    decode_tokens,
)

DENSE_S12_SOURCES = {"wikiart_ext", "wikiart_s1", "mitsua", "nga", "cma", "british_library", "oldbookillustrations"}


def pil_to_norm_tensor(im, size=256):
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (2.0 / 255.0) - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def make_blank_canvas(size=256):
    # Cream paper blank canvas (#fffdf6) in [-1, 1]
    c = torch.empty((3, size, size), dtype=torch.float32)
    c[0].fill_(255.0 / 127.5 - 1.0)
    c[1].fill_(253.0 / 127.5 - 1.0)
    c[2].fill_(246.0 / 127.5 - 1.0)
    return c


def fast_rasterize_records_pil(records, size=256):
    """Fast ~1.5ms PIL approximation of drawing.js canvas for closed-loop residual passes."""
    im = Image.new("RGB", (size, size), (255, 253, 246))
    if not records:
        return im
    draw = ImageDraw.Draw(im)
    scale = size / 200.0
    for r in records:
        prim = int(r["prim"])
        if prim == PRIM_EOS:
            break
        hex_c = decode_color_token(COLOR_BASE + int(r["color0"]))
        rgb = (int(hex_c[1:3], 16), int(hex_c[3:5], 16), int(hex_c[5:7], 16))
        pts = [(p[0] * scale, p[1] * scale) for p in r["verts_xy"]]
        if prim in (PRIM_FILL_FLAT, PRIM_FILL_GRAD):
            if len(pts) >= 3:
                draw.polygon(pts, fill=rgb)
        elif prim == PRIM_CURVED:
            if len(pts) >= 2:
                w = max(1, int(round(WEIGHT_LIST[int(r["weight_idx"])] * (size / 100.0))))
                draw.line(pts, fill=rgb, width=w, joint="curve")
    return im


class PainterDataset(Dataset):
    def __init__(
        self,
        rows,
        img_bin,
        img_idx_map,
        arch="stroke",
        canvas_bin="",
        canvas_idx_map=None,
        pass2_prob=0.30,
        max_strokes=320,
        max_verts=24,
        max_seq_len=3200,
        detail_weight=2.5,
        closed_loop=False,
        chunk_strokes=64,
        augment=True,
    ):
        self.rows = rows
        self.img_bin = str(img_bin)
        self.img_idx_map = img_idx_map
        self.arch = arch
        self.canvas_bin = str(canvas_bin) if canvas_bin else ""
        self.canvas_idx_map = canvas_idx_map or {}
        self.pass2_prob = pass2_prob
        self.max_strokes = max_strokes
        self.max_verts = max_verts
        self.max_seq_len = max_seq_len
        self.detail_weight = detail_weight
        self.closed_loop = closed_loop
        self.chunk_strokes = chunk_strokes
        self.augment = augment
        self._fd = None
        self._cfd = None
        self._pid = None

    def _get_fds(self):
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            self._fd = os.open(self.img_bin, os.O_RDONLY)
            if self.canvas_bin and Path(self.canvas_bin).exists():
                self._cfd = os.open(self.canvas_bin, os.O_RDONLY)
            self._pid = pid
        return self._fd, self._cfd

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        rid, src, dj = self.rows[idx]
        rng = np.random.default_rng() if self.augment else None
        doc = json.loads(dj)

        fd, cfd = self._get_fds()
        off, length = self.img_idx_map[rid]
        im = Image.open(io.BytesIO(os.pread(fd, length, off))).convert("RGB")

        # Unified Pass 1 (blank) + Pass 2 (partial canvas) mixing
        use_pass2 = bool(self.augment and cfd is not None and rid in self.canvas_idx_map and float(rng.random()) < self.pass2_prob)
        c_im = None
        if use_pass2:
            co, cl = self.canvas_idx_map[rid]
            c_im = Image.open(io.BytesIO(os.pread(cfd, cl, co))).convert("RGB")

        if self.arch == "stroke":
            all_recs, _, aug_info = doc_to_stroke_records(
                doc,
                max_strokes=319,
                max_fill_verts=self.max_verts,
                rng=rng,
                augment=self.augment,
                allow_geom_aug=False,
                return_aug=True,
            )
            if self.augment:
                im = apply_image_augmentation(im, aug_info)
                if c_im is not None:
                    c_im = apply_image_augmentation(c_im, aug_info)

            pass_id = 0
            if self.closed_loop:
                # Explicit 4-stage topological decomposition:
                #   0: L0 base + washes (<=26)
                #   1: L1 coarse silhouettes (first half of L1, <=56)
                #   2: L1 focal polygons l1_res1/l1_res2 (second half of L1, <=64)
                #   3: L2 detail/liner curves (<=96)
                l0 = [r for r in all_recs if r["layer"] == 0]
                l1 = [r for r in all_recs if r["layer"] == 1]
                l2 = [r for r in all_recs if r["layer"] == 2]
                mid_l1 = max(1, len(l1) // 2)
                stages = [l0[:26], l1[:mid_l1][:self.chunk_strokes], l1[mid_l1:][:self.chunk_strokes], l2[:self.chunk_strokes]]
                pass_id = int(rng.integers(0, 4)) if rng is not None else 0
                prev_recs = []
                for s_i in range(pass_id):
                    prev_recs.extend(stages[s_i])
                c_im = fast_rasterize_records_pil(prev_recs, size=256) if prev_recs else None
                recs = stages[pass_id]
                T = self.chunk_strokes + 1
            else:
                recs = all_recs[: self.max_strokes - 1]
                T = self.max_strokes

            # Pack fixed-shape tensors (T)
            V = self.max_verts
            prim = np.full(T, PRIM_EOS, dtype=np.int64)
            layer = np.zeros(T, dtype=np.int64)
            dir_idx = np.zeros(T, dtype=np.int64)
            c0 = np.zeros(T, dtype=np.int64)
            c1 = np.zeros(T, dtype=np.int64)
            soft = np.zeros(T, dtype=np.int64)
            weight = np.zeros(T, dtype=np.int64)
            opac = np.zeros(T, dtype=np.int64)
            has_p = np.zeros(T, dtype=np.int64)
            p_mag = np.zeros(T, dtype=np.int64)
            ax = np.zeros(T, dtype=np.int64)
            ay = np.zeros(T, dtype=np.int64)
            nv = np.full(T, 3, dtype=np.int64)
            vx = np.zeros((T, V), dtype=np.int64)
            vy = np.zeros((T, V), dtype=np.int64)
            geom6 = np.zeros((T, 6), dtype=np.float32)
            valid = np.zeros(T, dtype=np.bool_)
            weights = np.ones(T, dtype=np.float32)

            n_rec = min(len(recs), T - 1)
            for i in range(n_rec):
                r = recs[i]
                prim[i] = r["prim"]
                layer[i] = r["layer"]
                dir_idx[i] = r["dir_idx"]
                c0[i] = r["color0"]
                c1[i] = r["color1"]
                soft[i] = r["soft_idx"]
                weight[i] = r["weight_idx"]
                opac[i] = r["opac_idx"]
                has_p[i] = r["has_pressure"]
                p_mag[i] = r["press_mag_idx"]
                ax[i] = r["anchor_x"]
                ay[i] = r["anchor_y"]
                n_v = min(V, int(r["n_verts"]))
                nv[i] = n_v
                pts = r["verts_xy"][:n_v]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                vx[i, :n_v] = xs
                vy[i, :n_v] = ys
                geom6[i] = [
                    sum(xs) / (n_v * 100.0) - 1.0,
                    sum(ys) / (n_v * 100.0) - 1.0,
                    min(xs) / 100.0 - 1.0,
                    min(ys) / 100.0 - 1.0,
                    max(xs) / 100.0 - 1.0,
                    max(ys) / 100.0 - 1.0,
                ]
                valid[i] = True
                if self.detail_weight > 1.0:
                    if r["layer"] == 2:
                        weights[i] = self.detail_weight
                    elif r["layer"] == 1:
                        # Coordinates are in half-units (0..200 => canvas area = dx*dy/4)
                        bbox_area = ((max(xs) - min(xs)) * (max(ys) - min(ys))) * 0.25
                        if bbox_area < 225.0:
                            weights[i] = self.detail_weight
            # EOS token at position n_rec
            prim[n_rec] = PRIM_EOS
            valid[n_rec] = True

            tgt = pil_to_norm_tensor(im, 256)
            canv = pil_to_norm_tensor(c_im, 256) if c_im is not None else make_blank_canvas(256)
            return {
                "tgt": tgt,
                "canv": canv,
                "pass_id": torch.tensor(pass_id, dtype=torch.long),
                "prim": torch.from_numpy(prim),
                "layer": torch.from_numpy(layer),
                "dir_idx": torch.from_numpy(dir_idx),
                "c0": torch.from_numpy(c0),
                "c1": torch.from_numpy(c1),
                "soft": torch.from_numpy(soft),
                "weight": torch.from_numpy(weight),
                "opac": torch.from_numpy(opac),
                "has_p": torch.from_numpy(has_p),
                "p_mag": torch.from_numpy(p_mag),
                "ax": torch.from_numpy(ax),
                "ay": torch.from_numpy(ay),
                "nv": torch.from_numpy(nv),
                "verts_x": torch.from_numpy(vx),
                "verts_y": torch.from_numpy(vy),
                "geom6": torch.from_numpy(geom6),
                "valid": torch.from_numpy(valid),
                "weights": torch.from_numpy(weights),
            }
        else:
            # Scalar control: balanced ~3,200-token v3 encoding with synchronized flip + HSV aug
            recs, _, aug_info = doc_to_stroke_records(
                doc, max_strokes=174, max_fill_verts=16, max_l0_washes=16, max_l1=80, max_l2=76,
                rng=rng, augment=self.augment, allow_geom_aug=False, return_aug=True,
            )
            if self.augment:
                im = apply_image_augmentation(im, aug_info)
                if c_im is not None:
                    c_im = apply_image_augmentation(c_im, aug_info)
            toks = stroke_records_to_v3_tokens(recs, max_fill_verts=16)[: self.max_seq_len]
            if toks[-1] != EOS:
                toks[-1] = EOS
            arr = np.full(self.max_seq_len, PAD, dtype=np.int64)
            arr[: len(toks)] = toks
            tgt = pil_to_norm_tensor(im, 256)
            canv = pil_to_norm_tensor(c_im, 256) if c_im is not None else make_blank_canvas(256)
            return {
                "tgt": tgt,
                "canv": canv,
                "tokens": torch.from_numpy(arr),
            }


def maybe_degrade_target(tgt, ae_model, device, amp_dtype, degrade_prob=0.50):
    """Stage-2 robustness: randomly pass target through frozen AE + mild blur/noise."""
    if ae_model is None or degrade_prob <= 0.0:
        return tgt
    B = tgt.shape[0]
    mask = torch.rand(B, device=device) < degrade_prob
    if not mask.any():
        return tgt
    out = tgt.clone()
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        z, _, _ = ae_model.encode(tgt[mask], sample=False)
        # Mild latent noise (simulates Rectified-Flow planner imperfection)
        z = z + 0.08 * torch.randn_like(z)
        rec = ae_model.decode(z).to(tgt.dtype)
    out[mask] = rec
    return out


def render_docs_via_node(docs, svg2drawing_path, tmp_dir):
    proc = subprocess.Popen(
        ["node", str(svg2drawing_path), "--render-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    imgs = []
    try:
        for i, doc in enumerate(docs):
            out_png = str(Path(tmp_dir) / f"p_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png}) + "\n")
            proc.stdin.flush()
            resp = proc.stdout.readline()
            j = json.loads(resp)
            if not j.get("ok"):
                raise RuntimeError(f"Render error {i}: {j.get('error')}")
            imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs


def count_focal_and_l2(doc):
    small_l1 = 0
    l2 = 0
    for s in doc.get("strokes", []):
        l = int(s.get("layer", 0))
        if l == 2:
            l2 += 1
        elif l == 1 and s.get("brush") == "fill":
            pts = s.get("points", [])
            if pts:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                if (max(xs) - min(xs)) * (max(ys) - min(ys)) < 225.0:
                    small_l1 += 1
    return small_l1, l2


@torch.inference_mode()
def evaluate_painter(model, arch, val_rows, img_bin, img_idx_map, svg2drawing, out_jpg, device, amp_dtype, n_eval=24, closed_loop=False, chunk_strokes=64, n_passes=5):
    model.eval()
    # Balanced half dense_s12, half stage3
    dense_r = [r for r in val_rows if r[1] in DENSE_S12_SOURCES][: n_eval // 2]
    s3_r = [r for r in val_rows if r[1] not in DENSE_S12_SOURCES][: n_eval // 2]
    sel = dense_r + s3_r

    fd = os.open(img_bin, os.O_RDONLY)
    tgts_pil, tgts_norm, gt_docs, regimes = [], [], [], []
    blank = make_blank_canvas(256)
    try:
        for rid, src, dj in sel:
            off, length = img_idx_map[rid]
            im = Image.open(io.BytesIO(os.pread(fd, length, off))).convert("RGB")
            tgts_pil.append(im.resize((256, 256), Image.Resampling.LANCZOS))
            tgts_norm.append(pil_to_norm_tensor(im, 256))
            gt_docs.append(json.loads(dj))
            regimes.append("dense_s12" if src in DENSE_S12_SOURCES else "stage3")
    finally:
        os.close(fd)

    t0 = time.perf_counter()
    pred_docs = []
    if arch == "stroke" and closed_loop:
        # Explicit 4-stage closed-loop generation: Pass 0 (L0) -> Pass 1 (L1 coarse) -> Pass 2 (L1 focal) -> Pass 3 (L2)
        acc_recs = [[] for _ in range(len(sel))]
        canvs = [blank.clone() for _ in range(len(sel))]
        stage_specs = [(0, 0, 26), (1, 1, chunk_strokes), (2, 1, chunk_strokes), (3, 2, chunk_strokes)]
        for pid, flayer, max_s in stage_specs:
            pix9 = torch.stack([torch.cat([tgts_norm[j], canvs[j], tgts_norm[j] - canvs[j]], dim=0) for j in range(len(sel))], dim=0).to(device)
            for i in range(0, len(sel), 8):
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    recs_b = model.generate_strokes(
                        pix9[i : i + 8], max_strokes=max_s, temperature=0.50, pass_id=pid, force_layer=flayer
                    )
                for off_j, recs in enumerate(recs_b):
                    j = i + off_j
                    acc_recs[j].extend(recs)
                    canvs[j] = pil_to_norm_tensor(fast_rasterize_records_pil(acc_recs[j], size=256), 256)
        for recs in acc_recs:
            toks = stroke_records_to_v3_tokens(recs[:320], max_fill_verts=24)
            pred_docs.append(decode_tokens(toks))
    elif arch == "stroke":
        pix9 = torch.stack([torch.cat([t, blank, t - blank], dim=0) for t in tgts_norm], dim=0).to(device)
        for i in range(0, len(sel), 8):
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                recs_b = model.generate_strokes(pix9[i : i + 8], max_strokes=320, temperature=0.55)
            for recs in recs_b:
                toks = stroke_records_to_v3_tokens(recs, max_fill_verts=24)
                pred_docs.append(decode_tokens(toks))
    else:
        pix9 = torch.stack([torch.cat([t, blank, t - blank], dim=0) for t in tgts_norm], dim=0).to(device)
        for i in range(0, len(sel), 4):
            bs = min(4, len(sel) - i)
            dummy_txt = torch.zeros((bs, 1, model.cfg.text_dim), device=device, dtype=amp_dtype)
            dummy_m = torch.zeros((bs, 1), device=device, dtype=torch.bool)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                seqs = model.generate(
                    dummy_txt, dummy_m,
                    pixel_values=pix9[i : i + bs],
                    max_new_tokens=3180,
                    temperature=0.60,
                    top_p=0.92,
                    cfg_scale=1.0,
                    use_grammar=True,
                )
            for s in seqs.cpu().tolist():
                pred_docs.append(decode_tokens(s))
    gen_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmp_dir:
        pred_imgs = render_docs_via_node(pred_docs, svg2drawing, tmp_dir)

    psnr_by_reg = {"dense_s12": [], "stage3": []}
    s1_recalls, l2_recalls = [], []
    for i, (t_im, p_im, gt_d, pr_d, reg) in enumerate(zip(tgts_pil, pred_imgs, gt_docs, pred_docs, regimes)):
        a = np.asarray(t_im.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        b = np.asarray(p_im.resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        psnr = float(-10.0 * np.log10(float(np.mean((a - b) ** 2)) + 1e-12))
        psnr_by_reg[reg].append(psnr)
        gt_s1, gt_l2 = count_focal_and_l2(gt_d)
        pr_s1, pr_l2 = count_focal_and_l2(pr_d)
        s1_recalls.append(min(1.5, pr_s1 / max(1, gt_s1)))
        l2_recalls.append(min(1.5, pr_l2 / max(1, gt_l2)))

    # Save compact <2MB JPEG contact sheet (first 8 items: [Target | Painted | 3x Abs Diff])
    n_show = min(8, len(sel))
    tile, pad = 224, 6
    sheet = Image.new("RGB", (3 * tile + 4 * pad, n_show * tile + (n_show + 1) * pad + 24), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for ci, lbl in enumerate(("Target (256)", f"Painted ({arch})", "3x Abs Diff")):
        draw.text((pad + ci * (tile + pad) + 6, 4), lbl, fill=(235, 235, 240))
    for i in range(n_show):
        im_t = tgts_pil[i].resize((tile, tile), Image.Resampling.LANCZOS)
        im_p = pred_imgs[i].resize((tile, tile), Image.Resampling.LANCZOS)
        diff = np.clip(np.abs(np.asarray(im_t, dtype=np.int16) - np.asarray(im_p, dtype=np.int16)) * 3, 0, 255).astype(np.uint8)
        im_d = Image.fromarray(diff, mode="RGB")
        y0 = 24 + pad + i * (tile + pad)
        for ci, panel in enumerate((im_t, im_p, im_d)):
            sheet.paste(panel, (pad + ci * (tile + pad), y0))
    sheet.save(out_jpg, format="JPEG", quality=86, optimize=True)

    all_psnr = psnr_by_reg["dense_s12"] + psnr_by_reg["stage3"]
    return {
        "psnr_all": round(float(np.mean(all_psnr)), 3),
        "psnr_dense_s12": round(float(np.mean(psnr_by_reg["dense_s12"])), 3) if psnr_by_reg["dense_s12"] else 0.0,
        "psnr_stage3": round(float(np.mean(psnr_by_reg["stage3"])), 3) if psnr_by_reg["stage3"] else 0.0,
        "small_l1_ratio": round(float(np.mean(s1_recalls)), 3),
        "l2_ratio": round(float(np.mean(l2_recalls)), 3),
        "gen_sec_per_img": round(gen_s / max(1, len(sel)), 3),
    }


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["stroke", "scalar"], required=True)
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--img-bin", required=True)
    ap.add_argument("--img-idx", required=True)
    ap.add_argument("--split-parquet", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--canvas-bin", default="")
    ap.add_argument("--canvas-idx", default="")
    ap.add_argument("--ae-ckpt", default="", help="Optional Stage-2 AE checkpoint for degraded target plans")
    ap.add_argument("--ae-degrade-prob", type=float, default=0.50)
    ap.add_argument("--max-train-rows", type=int, default=40000, help="40000 for Gate G0 pilot, 0 for full 221k Stage 2")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--detail-weight", type=float, default=2.5)
    ap.add_argument("--n-vis-layers", type=int, default=0, help="Global ViT encoder layers over 32x32 FPN tokens (e.g. 4 = +10M)")
    ap.add_argument("--closed-loop", action="store_true", help="Closed-loop multi-pass residual stroke training/eval (64 strokes/pass)")
    ap.add_argument("--chunk-strokes", type=int, default=64)
    ap.add_argument("--n-passes", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--grad-checkpoint", action="store_true")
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

    # Load split + image indexes
    stbl = pq.read_table(args.split_parquet, columns=["id", "split"])
    split_map = {str(rid): sp for rid, sp in zip(stbl.column("id").to_pylist(), stbl.column("split").to_pylist())}
    itbl = pq.read_table(args.img_idx, columns=["id", "offset", "length"])
    img_idx_map = {str(rid): (int(o), int(l)) for rid, o, l in zip(itbl.column("id").to_pylist(), itbl.column("offset").to_pylist(), itbl.column("length").to_pylist())}

    canvas_idx_map = {}
    if args.canvas_idx and Path(args.canvas_idx).exists():
        ctbl = pq.read_table(args.canvas_idx, columns=["id", "offset", "length"])
        canvas_idx_map = {str(rid): (int(o), int(l)) for rid, o, l in zip(ctbl.column("id").to_pylist(), ctbl.column("offset").to_pylist(), ctbl.column("length").to_pylist())}

    train_rows, val_rows = [], []
    pf = pq.ParquetFile(args.train_parquet)
    for batch in pf.iter_batches(batch_size=4096, columns=["id", "source", "drawing_json"]):
        for rid, src, dj in zip(batch.column("id").to_pylist(), batch.column("source").to_pylist(), batch.column("drawing_json").to_pylist()):
            rid_s = str(rid)
            if rid_s not in img_idx_map:
                continue
            sp = split_map.get(rid_s)
            if sp == "train":
                train_rows.append((rid_s, str(src), dj))
            elif sp == "val":
                val_rows.append((rid_s, str(src), dj))

    if args.max_train_rows > 0 and len(train_rows) > args.max_train_rows:
        rng_sub = np.random.default_rng(1337)
        idx_sub = rng_sub.choice(len(train_rows), size=args.max_train_rows, replace=False)
        train_rows = [train_rows[int(i)] for i in sorted(idx_sub)]

    ds = PainterDataset(
        train_rows, args.img_bin, img_idx_map, arch=args.arch,
        canvas_bin=args.canvas_bin, canvas_idx_map=canvas_idx_map,
        detail_weight=args.detail_weight, closed_loop=args.closed_loop,
        chunk_strokes=args.chunk_strokes, augment=True,
    )
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp else None
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0),
    )

    if args.arch == "stroke":
        cfg = StrokePainterConfig(n_vis_layers=args.n_vis_layers)
        model = StrokePainter(cfg).to(device)
        model.grad_checkpointing = args.grad_checkpoint
    else:
        cfg = PaintGPTConfig(
            max_seq_len=3200, d_model=512, n_layers=8, n_heads=8, d_ff=1368,
            text_dim=384, img_dim=512, img_patches=1024, use_pixel_fpn=True, fpn_in_ch=9,
        )
        model = PaintGPT(cfg).to(device)
        model.grad_checkpointing = args.grad_checkpoint

    ae_model = None
    if args.ae_ckpt and Path(args.ae_ckpt).exists():
        ae_ck = torch.load(args.ae_ckpt, map_location="cpu", weights_only=False)
        ae_model = LatentAE(LatentAEConfig(**ae_ck["cfg"])).to(device).eval()
        ae_model.load_state_dict(ae_ck["model"])
        for p in ae_model.parameters():
            p.requires_grad_(False)

    if rank == 0:
        n_m = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"Painter ({args.arch}) = {n_m:.2f}M | train={len(train_rows):,} val={len(val_rows):,} "
            f"| eff_bs={args.batch_size*args.grad_accum*world_size} | ae_degrade={ae_model is not None}",
            flush=True,
        )

    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=(args.arch == "scalar"))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    use_bf16 = (device.type == "cuda" and not is_volta and torch.cuda.is_bf16_supported())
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
            print(f"Resumed Painter ({args.arch}) from step {step} (best_psnr={best_psnr:.2f} dB)", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * float(s + 1) / float(max(1, args.warmup))
        prog = float(s - args.warmup) / float(max(1, args.steps - args.warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    t0 = time.perf_counter()
    epoch = 0
    micro = 0
    opt.zero_grad(set_to_none=True)
    model.train()

    while step < args.steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for batch in loader:
            if step >= args.steps:
                break
            tgt = batch["tgt"].to(device, non_blocking=True)
            canv = batch["canv"].to(device, non_blocking=True)
            tgt_in = maybe_degrade_target(tgt, ae_model, device, amp_dtype, degrade_prob=args.ae_degrade_prob)
            pix9 = torch.cat([tgt_in, canv, tgt_in - canv], dim=1)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                if args.arch == "stroke":
                    b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k not in ("tgt", "canv", "pass_id")}
                    pid_b = batch["pass_id"].to(device, non_blocking=True) if args.closed_loop else None
                    loss, stats = (
                        model.module.forward_loss(pix9, b_dev, pass_id=pid_b)
                        if ddp
                        else model.forward_loss(pix9, b_dev, pass_id=pid_b)
                    )
                else:
                    toks = batch["tokens"].to(device, non_blocking=True)
                    _, loss = model(toks[:, :-1], text_feats=None, pixel_values=pix9, targets=toks[:, 1:])
                    stats = {"loss": float(loss.item())}
                loss = loss / float(args.grad_accum)

            scaler.scale(loss).backward()
            micro += 1
            if micro % args.grad_accum != 0:
                continue

            lr = lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = lr
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            if rank == 0 and (step % 100 == 0 or step == 1):
                extra = f" verts={stats['verts']:.3f} c0={stats['c0']:.3f}" if "verts" in stats else ""
                print(
                    f"step {step}/{args.steps} | loss={stats['loss']:.4f}{extra} lr={lr:.2e} | {time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                atomic_save(
                    {"arch": args.arch, "cfg": asdict(cfg), "model": raw_model.state_dict(), "opt": opt.state_dict(), "step": step, "best_psnr": best_psnr},
                    ckpt_latest,
                )

            if step % args.eval_every == 0 or step == args.steps:
                if rank == 0:
                    metrics = evaluate_painter(
                        raw_model, args.arch, val_rows, args.img_bin, img_idx_map, args.svg2drawing,
                        out_dir / f"val_recon_step{step:06d}.jpg", device, amp_dtype, n_eval=24,
                        closed_loop=args.closed_loop, chunk_strokes=args.chunk_strokes, n_passes=args.n_passes,
                    )
                    print(
                        f"step {step}/{args.steps} | VAL psnr={metrics['psnr_all']:.2f}dB "
                        f"(dense={metrics['psnr_dense_s12']:.2f}, s3={metrics['psnr_stage3']:.2f}) "
                        f"| small_l1={metrics['small_l1_ratio']:.2f} l2={metrics['l2_ratio']:.2f} "
                        f"| {metrics['gen_sec_per_img']:.2f}s/img",
                        flush=True,
                    )
                    (out_dir / "val_metrics.json").write_text(json.dumps({"step": step, **metrics}, indent=2))
                    if metrics["psnr_all"] > best_psnr:
                        best_psnr = metrics["psnr_all"]
                        atomic_save(
                            {"arch": args.arch, "cfg": asdict(cfg), "model": raw_model.state_dict(), "step": step, "metrics": metrics},
                            out_dir / "checkpoint_best.pt",
                        )
                    model.train()
                if ddp:
                    dist.barrier()

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
