"""
End-to-End Standalone PaintGPT Evaluation & Warm Batch-1 CPU/GPU Latency Benchmark.

Zero pretrained models at inference:
  Prompt -> BPE 8k -> Text Encoder T (~13.95M) -> Rectified-Flow DiT Planner P (~65M, 20 steps)
         -> AE Decoder A.dec (~7.76M) -> 256x256 Internal Painting Plan
         -> Unified 9-Ch FPN+ViT Vector Painter V (~53M) -> Native drawing.js v1 JSON -> Sharp PNG.

Outputs:
  - Compact <2MB JPEG contact sheets (Plan vs. Native drawing.js Painting across all 12 unseen minimal pairs)
  - Exact unique inference parameter counts (<150M hard cap verification)
  - Warm batch-1 end-to-end latency on both CPU (<30s target) and GPU (<=3s target)
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paintgpt.latent_ae import LatentAEConfig, LatentDecoder  # noqa: E402
from paintgpt.model import PaintGPT, PaintGPTConfig  # noqa: E402
from paintgpt.planner_dit import PlannerDiT, PlannerDiTConfig  # noqa: E402
from paintgpt.text_encoder import PaintGPTTextEncoder, TextEncoderConfig  # noqa: E402
from paintgpt.tokenizer import decode_tokens  # noqa: E402
from paintgpt.train_g0_pilot import make_blank_canvas  # noqa: E402
from paintgpt.train_text_encoder import encode_text_bpe  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def tensor_to_pil(t):
    arr = ((t.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().numpy()
    return Image.fromarray(arr.transpose(1, 2, 0), mode="RGB")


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
            out_png = str(Path(tmp_dir) / f"e2e_{i:04d}.png")
            proc.stdin.write(json.dumps({"doc": doc, "out_png": out_png}) + "\n")
            proc.stdin.flush()
            j = json.loads(proc.stdout.readline())
            if not j.get("ok"):
                raise RuntimeError(f"Render error {i}: {j.get('error')}")
            imgs.append(Image.open(out_png).convert("RGB"))
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=30)
    return imgs


def load_pipeline(planner_ckpt, ae_ckpt, painter_ckpt, bpe_path, device, dtype):
    p_ck = torch.load(planner_ckpt, map_location="cpu", weights_only=False)
    ae_ck = torch.load(ae_ckpt, map_location="cpu", weights_only=False)
    v_ck = torch.load(painter_ckpt, map_location="cpu", weights_only=False)

    t_cfg = TextEncoderConfig(**p_ck["text_cfg"])
    T_mod = PaintGPTTextEncoder(t_cfg)
    T_mod.load_state_dict(p_ck["text_encoder"])

    p_cfg = PlannerDiTConfig(**p_ck["planner_cfg"])
    P_mod = PlannerDiT(p_cfg)
    P_mod.load_state_dict(p_ck["ema_planner"])

    ae_cfg = LatentAEConfig(**ae_ck["cfg"])
    A_dec = LatentDecoder(ae_cfg)
    if "decoder" in ae_ck:
        A_dec.load_state_dict(ae_ck["decoder"])
    else:
        A_dec.load_state_dict({k.replace("decoder.", ""): v for k, v in ae_ck["model"].items() if k.startswith("decoder.")})

    v_cfg = PaintGPTConfig(**v_ck["cfg"])
    V_mod = PaintGPT(v_cfg)
    V_mod.load_state_dict(v_ck["model"])

    T_mod = T_mod.to(device=device, dtype=dtype).eval()
    P_mod = P_mod.to(device=device, dtype=dtype).eval()
    A_dec = A_dec.to(device=device, dtype=dtype).eval()
    V_mod = V_mod.to(device=device, dtype=dtype).eval()

    tok = Tokenizer.from_file(bpe_path)
    z_mean = float(p_ck.get("latent_mean", 0.0))
    z_std = float(p_ck.get("latent_std", 1.0))
    return tok, T_mod, P_mod, A_dec, V_mod, z_mean, z_std


@torch.inference_mode()
def run_one(prompt, tok, T_mod, P_mod, A_dec, V_mod, z_mean, z_std, device, dtype, flow_steps=20, cfg_scale=4.5, seed=2026):
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    _sync()
    t0 = time.perf_counter()
    ids_c, m_c = encode_text_bpe(tok, prompt, max_len=T_mod.cfg.max_seq_len)
    ids_u, m_u = encode_text_bpe(tok, "", max_len=T_mod.cfg.max_seq_len)
    ids = torch.tensor([ids_c, ids_u], dtype=torch.long, device=device)
    mask = torch.tensor([m_c, m_u], dtype=torch.bool, device=device)

    seq, pool = T_mod(ids, mask)
    _sync()
    t_txt = time.perf_counter()

    gen = torch.Generator(device=device).manual_seed(seed)
    z = P_mod.sample_euler(
        seq[0:1], pool[0:1], mask[0:1],
        seq[1:2], pool[1:2], mask[1:2],
        steps=flow_steps, cfg_scale=cfg_scale, generator=gen,
    )
    _sync()
    t_plan = time.perf_counter()

    plan_t = A_dec((z * z_std + z_mean).to(dtype)).clamp(-1.0, 1.0)
    _sync()
    t_dec = time.perf_counter()

    blank = make_blank_canvas(256).unsqueeze(0).to(device=device, dtype=dtype)
    pix9 = torch.cat([plan_t, blank, plan_t - blank], dim=1)
    toks = V_mod.generate_fast(pix9, max_new_tokens=3180, temperature=0.60, top_p=0.92)
    doc = decode_tokens(toks[0].cpu().tolist())
    _sync()
    t_vec = time.perf_counter()

    timings = {
        "T_ms": round((t_txt - t0) * 1000.0, 2),
        "P_s": round(t_plan - t_txt, 3),
        "A_dec_ms": round((t_dec - t_plan) * 1000.0, 2),
        "V_s": round(t_vec - t_dec, 3),
        "total_s": round(t_vec - t0, 3),
        "n_strokes": len(doc["strokes"]),
        "n_tokens": int(toks.shape[1]),
    }
    return tensor_to_pil(plan_t[0]), doc, timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner-ckpt", required=True)
    ap.add_argument("--ae-ckpt", required=True)
    ap.add_argument("--painter-ckpt", required=True)
    ap.add_argument("--bpe-path", required=True)
    ap.add_argument("--minimal-pairs", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cpu-threads", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = json.loads(Path(args.minimal_pairs).read_text())

    # 1. GPU evaluation across all 24 minimal-pair prompts
    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_volta = (gpu_dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    gpu_dtype = torch.float16 if (gpu_dev.type == "cuda" and is_volta) else (torch.bfloat16 if gpu_dev.type == "cuda" else torch.float32)

    tok, T_m, P_m, A_m, V_m, zm, zs = load_pipeline(args.planner_ckpt, args.ae_ckpt, args.painter_ckpt, args.bpe_path, gpu_dev, gpu_dtype)
    params_m = {
        "T_M": round(count_params(T_m) / 1e6, 2),
        "P_M": round(count_params(P_m) / 1e6, 2),
        "A_dec_M": round(count_params(A_m) / 1e6, 2),
        "V_M": round(count_params(V_m) / 1e6, 2),
    }
    params_m["total_unique_inference_M"] = round(sum(params_m.values()), 2)
    print(f"Unique inference params (M): {params_m}", flush=True)

    # Warmup GPU
    _, _, _ = run_one("A sailboat on a blue lake.", tok, T_m, P_m, A_m, V_m, zm, zs, gpu_dev, gpu_dtype)
    if gpu_dev.type == "cuda":
        torch.cuda.synchronize()

    plans, docs, slugs, gpu_times = [], [], [], []
    for pair in mp["pairs"]:
        for side in ("a", "b"):
            slug = pair[side]["slug"]
            prompt = pair[side]["prompt"]
            pl, doc, tm = run_one(prompt, tok, T_m, P_m, A_m, V_m, zm, zs, gpu_dev, gpu_dtype)
            plans.append(pl)
            docs.append(doc)
            slugs.append(slug)
            gpu_times.append(tm)
            (out_dir / f"{slug}.json").write_text(json.dumps(doc))

    with tempfile.TemporaryDirectory() as tmp_dir:
        paints = render_docs_via_node(docs, args.svg2drawing, tmp_dir)

    # Save compact <2MB JPEG contact sheets (12 rows x 4 cols: [Plan A | Paint A | Plan B | Paint B])
    tile, pad, lbl_h = 192, 6, 22
    n_pairs = len(mp["pairs"])
    sheet = Image.new("RGB", (4 * tile + 5 * pad, n_pairs * (tile + lbl_h + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    psnrs = []
    for pi, pair in enumerate(mp["pairs"]):
        ia, ib = 2 * pi, 2 * pi + 1
        y0 = pad + pi * (tile + lbl_h + pad)
        for ci, (im, lbl) in enumerate(
            [
                (plans[ia], f"Plan: {slugs[ia][:22]}"),
                (paints[ia], f"Paint: {slugs[ia][:22]}"),
                (plans[ib], f"Plan: {slugs[ib][:22]}"),
                (paints[ib], f"Paint: {slugs[ib][:22]}"),
            ]
        ):
            x0 = pad + ci * (tile + pad)
            sheet.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + lbl_h))
            draw.text((x0 + 4, y0 + 4), lbl, fill=(235, 235, 240))
        for idx in (ia, ib):
            a = np.asarray(plans[idx].resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            b = np.asarray(paints[idx].resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            psnrs.append(float(-10.0 * np.log10(float(np.mean((a - b) ** 2)) + 1e-12)))

    sheet_path = out_dir / "e2e_minimal_pairs_sheet.jpg"
    sheet.save(sheet_path, format="JPEG", quality=86, optimize=True)

    # 2. Warm batch-1 CPU latency measurement
    del T_m, P_m, A_m, V_m
    if gpu_dev.type == "cuda":
        torch.cuda.empty_cache()
    torch.set_num_threads(args.cpu_threads)
    tok_c, Tc, Pc, Ac, Vc, zm, zs = load_pipeline(args.planner_ckpt, args.ae_ckpt, args.painter_ckpt, args.bpe_path, torch.device("cpu"), torch.float32)
    _, _, _ = run_one("Warmup prompt.", tok_c, Tc, Pc, Ac, Vc, zm, zs, torch.device("cpu"), torch.float32)
    _, _, cpu_tm = run_one(mp["pairs"][0]["a"]["prompt"], tok_c, Tc, Pc, Ac, Vc, zm, zs, torch.device("cpu"), torch.float32)

    report = {
        "params_M": params_m,
        "plan_to_paint_psnr_mean": round(float(np.mean(psnrs)), 2),
        "gpu_warm_batch1_mean_s": round(float(np.mean([t["total_s"] for t in gpu_times])), 3),
        "gpu_sample_timing": gpu_times[0],
        "cpu_warm_batch1_timing": cpu_tm,
        "sheet_path": str(sheet_path),
        "sheet_kb": round(sheet_path.stat().st_size / 1024.0, 1),
    }
    (out_dir / "e2e_eval_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
