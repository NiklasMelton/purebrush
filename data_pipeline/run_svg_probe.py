"""Stage 0 SVG -> drawing.js benchmark on real OmniSVG/MMSVG-Illustration and OpenClipart samples."""
import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from picosvg.svg import SVG
from transformers import AutoModel, AutoProcessor


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def try_picosvg(svg_str, timeout_s=2):
    if len(svg_str) > 150_000:
        return None, "too_large"
    if "<filter" in svg_str or "<feGaussianBlur" in svg_str:
        return None, "has_filter"
    old = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(timeout_s)
    try:
        out = SVG.fromstring(svg_str).topicosvg().tostring()
        return out, "ok"
    except _Timeout:
        return svg_str, "timeout"
    except Exception:
        return svg_str, "err"
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def load_siglip2(device):
    name = "google/siglip2-so400m-patch14-224"
    dtype = torch.float32 if (device == "cpu" or torch.cuda.get_device_capability(0)[0] < 8) else torch.float16
    if device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8:
        torch.backends.cudnn.enabled = False
    proc = AutoProcessor.from_pretrained(name, local_files_only=True)
    model = AutoModel.from_pretrained(name, torch_dtype=dtype, local_files_only=True).to(device).eval()
    return proc, model, dtype


@torch.inference_mode()
def siglip_cosine(proc, model, dtype, device, img_a, img_b):
    inputs = proc(images=[img_a, img_b], return_tensors="pt").to(device)
    feats = model.get_image_features(pixel_values=inputs["pixel_values"].to(dtype))
    if not torch.is_tensor(feats):
        feats = feats.pooler_output
    feats = feats.float()
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return float((feats[0] * feats[1]).sum().item())


def make_contact_sheet(pairs, out_path, cols=4):
    if not pairs:
        return
    tile = 220
    rows = (len(pairs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tile * 2 + 8), rows * (tile + 24)), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, orig_p, djs_p) in enumerate(pairs):
        r, c = divmod(idx, cols)
        x0 = c * (tile * 2 + 8)
        y0 = r * (tile + 24)
        im_o = Image.open(orig_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        im_d = Image.open(djs_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(im_o, (x0, y0 + 20))
        sheet.paste(im_d, (x0 + tile + 2, y0 + 20))
        draw.text((x0 + 4, y0 + 3), label[:52], fill=(20, 20, 20))
    sheet.save(out_path)


def run_corpus(name, parquet_path, svg2djs_path, out_dir, proc, model, dtype, device, max_n=200):
    t_start = time.perf_counter()
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()[:max_n]
    work = out_dir / name
    work.mkdir(parents=True, exist_ok=True)

    reqs = []
    pico_ok = 0
    skipped_large = 0
    skipped_filter = 0
    pico_timeouts = 0
    for i, r in enumerate(rows):
        orig_svg = r["svg"]
        flat_svg, status = try_picosvg(orig_svg)
        if status == "too_large":
            skipped_large += 1
            continue
        if status == "has_filter":
            skipped_filter += 1
            continue
        if status == "ok":
            pico_ok += 1
        elif status == "timeout":
            pico_timeouts += 1
        reqs.append({
            "id": f"{name}_{i:04d}",
            "orig_svg": orig_svg,
            "flat_svg": flat_svg,
            "out_orig_png": str(work / f"{i:04d}_orig.png"),
            "out_djs_png": str(work / f"{i:04d}_djs.png"),
            "out_json": str(work / f"{i:04d}.json"),
        })

    results = []
    node_timeouts = 0
    for b0 in range(0, len(reqs), 20):
        chunk = reqs[b0 : b0 + 20]
        payload = "\n".join(json.dumps(x) for x in chunk) + "\n"
        try:
            res = subprocess.run(
                ["node", str(svg2djs_path), "--batch-jsonl"],
                input=payload, text=True, capture_output=True, timeout=30, check=True,
            )
            chunk_res = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
            while len(chunk_res) < len(chunk):
                chunk_res.append({"id": chunk[len(chunk_res)]["id"], "ok": False, "error": "missing"})
            results.extend(chunk_res[: len(chunk)])
        except subprocess.TimeoutExpired:
            node_timeouts += len(chunk)
            results.extend({"id": x["id"], "ok": False, "error": "node_timeout"} for x in chunk)

    maes, psnrs, cosines, strokes_l, tokens_l, colors_l = [], [], [], [], [], []
    scored_pairs = []
    for req, r in zip(reqs, results):
        if not r.get("ok"):
            continue
        p_o, p_d = Path(req["out_orig_png"]), Path(req["out_djs_png"])
        if not (p_o.exists() and p_d.exists()):
            continue
        im_o = Image.open(p_o).convert("RGB")
        im_d = Image.open(p_d).convert("RGB")
        a = np.asarray(im_o, np.float32) / 255.0
        b = np.asarray(im_d, np.float32) / 255.0
        mae = float(np.abs(a - b).mean())
        psnr = float(-10.0 * np.log10(((a - b) ** 2).mean() + 1e-12))
        cos = siglip_cosine(proc, model, dtype, device, im_o, im_d)
        r["mae"] = round(mae, 4)
        r["psnr"] = round(psnr, 2)
        r["siglip_cos"] = round(cos, 4)
        maes.append(mae); psnrs.append(psnr); cosines.append(cos)
        strokes_l.append(r["strokes"]); tokens_l.append(r["est_tokens"]); colors_l.append(r["colors"])
        scored_pairs.append((cos, r["strokes"], f"cos={cos:.2f} psnr={psnr:.1f} n={r['strokes']} c={r['colors']}", p_o, p_d))

    # Build a contact sheet of 12 representative high-color examples (median-to-top SigLIP fidelity)
    rich = [x for x in scored_pairs if x[1] >= 8]
    rich.sort(key=lambda x: -x[0])
    pick = rich[:12] if len(rich) >= 12 else scored_pairs[:12]
    make_contact_sheet([(x[2], x[3], x[4]) for x in pick], out_dir / f"{name}_contact_sheet.png", cols=3)

    summary = {
        "corpus": name,
        "total": len(rows),
        "skipped_gt_150kb": skipped_large,
        "skipped_has_filter": skipped_filter,
        "picosvg_ok": pico_ok,
        "picosvg_timeout": pico_timeouts,
        "node_timeout": node_timeouts,
        "transpile_ok": len(maes),
        "pass_rate_pct": round(100.0 * len(maes) / max(1, len(rows)), 1),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "median_strokes": float(np.median(strokes_l)) if strokes_l else 0,
        "p90_strokes": float(np.percentile(strokes_l, 90)) if strokes_l else 0,
        "median_tokens": float(np.median(tokens_l)) if tokens_l else 0,
        "median_colors": float(np.median(colors_l)) if colors_l else 0,
        "median_mae": round(float(np.median(maes)), 4) if maes else 0,
        "median_psnr": round(float(np.median(psnrs)), 2) if psnrs else 0,
        "median_siglip_cos": round(float(np.median(cosines)), 4) if cosines else 0,
        "pct_siglip_ge_085": round(100.0 * float(np.mean(np.array(cosines) >= 0.85)), 1) if cosines else 0,
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-n", type=int, default=200)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc, model, dtype = load_siglip2(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name, fname in [("mmsvg", "mmsvg_200.parquet"), ("openclipart", "openclipart_200.parquet")]:
        p = Path(args.samples_dir) / fname
        if p.exists():
            s = run_corpus(name, p, args.svg2drawing, out_dir, proc, model, dtype, device, args.max_n)
            summaries.append(s)
            print(json.dumps(s), flush=True)

    (out_dir / "svg_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
