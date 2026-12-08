"""
Stage 1B: Preemption-safe sharded v4 WikiArt -> Native drawing.js GPU Inverse Renderer.
  - Reads one Parquet input shard (750 paintings from Stage 1A)
  - Uses a persistent Node `svg2drawing.mjs --render-worker` subprocess (zero Node startup overhead)
  - Imports exact v4 pipeline from inverse_render_gpu.py
  - Checkpoints every 25 paintings to part_XXXX.parquet so Slurm requeue resumes with minimal loss
  - On shard completion, merges into shard_XX.parquet + shard_XX_summary.json + shard_XX_preview.png
"""
import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForDepthEstimation,
    AutoProcessor,
    pipeline,
)

# Import exact v4 primitives from sibling inverse_render_gpu.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inverse_render_gpu as v4  # noqa: E402


class NodeRenderWorker:
    def __init__(self, svg2drawing_mjs):
        self.svg2drawing_mjs = str(svg2drawing_mjs)
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            ["node", self.svg2drawing_mjs, "--render-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def render(self, doc, out_png):
        payload = json.dumps({"doc": doc, "out_png": str(out_png)}) + "\n"
        try:
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline()
            if not resp_line:
                raise RuntimeError("Node render worker EOF")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"Node render error: {resp.get('error')}")
        except Exception:
            self.close()
            self._start()
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            if not resp.get("ok"):
                raise RuntimeError(f"Node render error after restart: {resp.get('error')}")
        return Image.open(out_png).convert("RGB")

    def close(self):
        try:
            if self.proc and self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def render_one_v4(
    pil_orig,
    worker,
    tmp_dir,
    depth_proc,
    depth_model,
    sam_pipe,
    sig_proc,
    sig_model,
    media_feats,
    model_dtype,
    device,
    wash_strokes,
    detail_strokes,
    liner_strokes,
):
    t_total = time.perf_counter()
    if pil_orig.size != (400, 400):
        pil_orig = pil_orig.resize((400, 400), Image.Resampling.LANCZOS)
    target_400 = np.asarray(pil_orig, dtype=np.float32) / 255.0
    target_wash = np.asarray(pil_orig.resize((v4.WASH_RES, v4.WASH_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    target_det = np.asarray(pil_orig.resize((v4.DETAIL_RES, v4.DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    gray_400 = cv2.cvtColor((target_400 * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad_mag = np.sqrt(cv2.Sobel(gray_400, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray_400, cv2.CV_32F, 0, 1, ksize=3) ** 2)

    p_l0b = tmp_dir / "l0b.png"
    p_sam = tmp_dir / "sam.png"
    p_r1 = tmp_dir / "r1.png"
    p_l01 = tmp_dir / "l01.png"
    p_l2a = tmp_dir / "l2a.png"
    p_fin = tmp_dir / "fin.png"

    # 1. Depth + SAM 2.1
    depth_400 = v4.estimate_depth(depth_proc, depth_model, device, pil_orig)
    raw_masks = v4.extract_sam2_masks(sam_pipe, pil_orig)

    # 2. Layer 0 washes under foreground
    l0_base = v4.fit_layer0_background(target_400, depth_400)
    l0b_png = worker.render({"version": 1, "strokes": l0_base}, p_l0b)
    base_wash = np.asarray(l0b_png.resize((v4.WASH_RES, v4.WASH_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    depth_wash = cv2.resize(depth_400, (v4.WASH_RES, v4.WASH_RES), interpolation=cv2.INTER_AREA)
    bg_weight = np.clip(1.25 - depth_wash, 0.25, 1.0).astype(np.float32)
    l0_washes = v4.optimize_stage_cuda(
        target_wash, base_wash, wash_strokes, steps=60, mode="wash", layer_idx=0, device=device, seed=101, weight_map_np=bg_weight
    )
    l0 = l0_base + l0_washes

    # 3. Layer 1 SAM + 2-round residual sub-polygons
    l1_sam, kept_masks, _ = v4.fit_layer1_regions(target_400, depth_400, raw_masks, grad_mag, max_regions=64)
    sam_png = worker.render({"version": 1, "strokes": l0 + l1_sam}, p_sam)
    sam_arr = np.asarray(sam_png, dtype=np.float32) / 255.0

    l1_res1 = v4.fit_residual_polygons(target_400, sam_arr, depth_400, grad_mag, max_polys=28, err_thresh=0.11, min_comp_px=18, k_max=10)
    r1_png = worker.render({"version": 1, "strokes": l0 + l1_sam + l1_res1}, p_r1)
    r1_arr = np.asarray(r1_png, dtype=np.float32) / 255.0

    l1_res2 = v4.fit_residual_polygons(target_400, r1_arr, depth_400, grad_mag, max_polys=24, err_thresh=0.095, min_comp_px=10, k_max=10)
    l1 = l1_sam + l1_res1 + l1_res2
    l01_png = worker.render({"version": 1, "strokes": l0 + l1}, p_l01)

    # 4. Layer 2A crisp detail + Layer 2B ultra-fine pressure liner strokes at 256x256
    base_det1 = np.asarray(l01_png.resize((v4.DETAIL_RES, v4.DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    l2a = v4.optimize_stage_cuda(target_det, base_det1, detail_strokes, steps=90, mode="detail", layer_idx=2, device=device, seed=202)
    l2a_png = worker.render({"version": 1, "strokes": l0 + l1 + l2a}, p_l2a)

    base_det2 = np.asarray(l2a_png.resize((v4.DETAIL_RES, v4.DETAIL_RES), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    l2b = v4.optimize_stage_cuda(target_det, base_det2, liner_strokes, steps=90, mode="liner", layer_idx=2, device=device, seed=303)

    # 5. Final exact render + metrics
    doc_final = {"version": 1, "strokes": l0 + l1 + l2a + l2b}
    final_png = worker.render(doc_final, p_fin)
    dt_total = time.perf_counter() - t_total

    f_arr = np.asarray(final_png, dtype=np.float32) / 255.0
    l01_arr = np.asarray(l01_png, dtype=np.float32) / 255.0
    mae_l01 = float(np.abs(target_400 - l01_arr).mean())
    mae_final = float(np.abs(target_400 - f_arr).mean())
    psnr = float(-10.0 * np.log10(((target_400 - f_arr) ** 2).mean() + 1e-12))
    cos, _ = v4.siglip_scores(sig_proc, sig_model, model_dtype, device, pil_orig, final_png, media_feats)
    n_pts = sum(len(s["points"]) for s in doc_final["strokes"])
    est_tok = len(doc_final["strokes"]) * 5 + n_pts * 2

    bio = io.BytesIO()
    final_png.save(bio, format="PNG", optimize=False)

    return {
        "doc": doc_final,
        "final_png": final_png,
        "final_png_bytes": bio.getvalue(),
        "mae_l01": round(mae_l01, 4),
        "mae_final": round(mae_final, 4),
        "psnr": round(psnr, 2),
        "siglip_cos": round(cos, 4),
        "total_strokes": len(doc_final["strokes"]),
        "total_points": n_pts,
        "est_tokens": est_tok,
        "time_s": round(dt_total, 2),
    }


def make_preview_sheet(pairs, out_path):
    if not pairs:
        return
    tile = 224
    # 2 pairs per row -> 4 tiles wide (Orig, Render, Orig, Render)
    rows_n = (len(pairs) + 1) // 2
    canvas = Image.new("RGB", (tile * 4 + 8, rows_n * (tile + 20)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    for idx, (orig_im, fin_im, label) in enumerate(pairs):
        r, c = divmod(idx, 2)
        x0 = c * (tile * 2 + 8)
        y0 = r * (tile + 20)
        canvas.paste(orig_im.resize((tile, tile), Image.Resampling.LANCZOS), (x0, y0 + 20))
        canvas.paste(fin_im.resize((tile, tile), Image.Resampling.LANCZOS), (x0 + tile, y0 + 20))
        draw.text((x0 + 4, y0 + 3), label, fill=(20, 20, 20))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-parquet", required=True)
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--svg2drawing", required=True)
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--wash-strokes", type=int, default=24)
    ap.add_argument("--detail-strokes", type=int, default=72)
    ap.add_argument("--liner-strokes", type=int, default=72)
    ap.add_argument("--psnr-gate", type=float, default=17.5)
    ap.add_argument("--cos-gate", type=float, default=0.60)
    args = ap.parse_args()

    shard_dir = Path(args.shard_dir)
    parts_dir = shard_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if (shard_dir / "COMPLETE").exists():
        print(f"Shard already COMPLETE: {shard_dir}", flush=True)
        return

    # Resume support: scan any already-written part_*.parquet files
    done_ids = set()
    existing_parts = sorted(parts_dir.glob("part_*.parquet"))
    for pp in existing_parts:
        try:
            tbl = pq.read_table(pp, columns=["id"])
            done_ids.update(tbl["id"].to_pylist())
        except Exception as e:
            print(f"Warning: removing corrupted partial checkpoint {pp}: {e}", flush=True)
            pp.unlink(missing_ok=True)
    next_part_idx = len(list(parts_dir.glob("part_*.parquet")))

    in_table = pq.read_table(args.input_parquet)
    in_rows = in_table.to_pylist()
    todo = [r for r in in_rows if r["id"] not in done_ids]
    print(f"Shard {shard_dir.name}: total={len(in_rows)} already_done={len(done_ids)} remaining={len(todo)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
    # Always use float32 for SAM 2.1 NMS compatibility on both H100 (TF32) and V100
    model_dtype = torch.float32
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}) dtype={model_dtype}", flush=True)

    if todo:
        depth_ckpt = "depth-anything/Depth-Anything-V2-Large-hf"
        depth_proc = AutoImageProcessor.from_pretrained(depth_ckpt, local_files_only=True)
        depth_model = AutoModelForDepthEstimation.from_pretrained(depth_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()

        sam_pipe = pipeline(
            "mask-generation",
            model="facebook/sam2.1-hiera-base-plus",
            device=0 if device == "cuda" else -1,
            dtype=model_dtype,
        )

        sig_ckpt = "google/siglip2-so400m-patch14-224"
        sig_proc = AutoProcessor.from_pretrained(sig_ckpt, local_files_only=True)
        sig_model = AutoModel.from_pretrained(sig_ckpt, torch_dtype=model_dtype, local_files_only=True).to(device).eval()
        media_feats = v4.precompute_media_text_feats(sig_proc, sig_model, device)

        worker = NodeRenderWorker(args.svg2drawing)
        buf = []
        preview_pairs = []
        consec_err = 0
        t_start = time.perf_counter()

        try:
            for i, r in enumerate(todo):
                pil_orig = Image.open(io.BytesIO(r["image_png"])).convert("RGB")
                try:
                    res = render_one_v4(
                        pil_orig, worker, tmp_dir,
                        depth_proc, depth_model, sam_pipe, sig_proc, sig_model, media_feats, model_dtype,
                        device, args.wash_strokes, args.detail_strokes, args.liner_strokes,
                    )
                    consec_err = 0
                    passed = bool(res["psnr"] >= args.psnr_gate and res["siglip_cos"] >= args.cos_gate)
                    buf.append({
                        "id": r["id"],
                        "wikiart_idx": int(r["wikiart_idx"]),
                        "artist": r["artist"],
                        "genre": r["genre"],
                        "style": r["style"],
                        "media_margin": float(r["media_margin"]),
                        "psnr": res["psnr"],
                        "siglip_cos": res["siglip_cos"],
                        "mae_l01": res["mae_l01"],
                        "mae_final": res["mae_final"],
                        "total_strokes": res["total_strokes"],
                        "total_points": res["total_points"],
                        "est_tokens": res["est_tokens"],
                        "passed_gate": passed,
                        "drawing_json": json.dumps(res["doc"], separators=(",", ":")),
                        "rendered_png": res["final_png_bytes"],
                        "time_s": res["time_s"],
                    })
                    if len(preview_pairs) < 12 and passed:
                        lbl = f"{r['id']} {r['genre'][:8]} PSNR={res['psnr']:.1f} cos={res['siglip_cos']:.3f}"
                        preview_pairs.append((pil_orig, res["final_png"], lbl))
                except Exception as e:
                    consec_err += 1
                    print(f"ERROR on {r['id']}: {e}", flush=True)
                    if consec_err >= 5:
                        raise RuntimeError(f"Aborting shard after {consec_err} consecutive errors; last: {e}") from e

                if len(buf) >= args.checkpoint_every:
                    part_tmp = parts_dir / f"part_{next_part_idx:04d}.parquet.tmp"
                    part_fin = parts_dir / f"part_{next_part_idx:04d}.parquet"
                    pq.write_table(pa.Table.from_pylist(buf), part_tmp, compression="zstd")
                    part_tmp.rename(part_fin)
                    next_part_idx += 1
                    elapsed = time.perf_counter() - t_start
                    rate = (i + 1) / max(1e-6, elapsed)
                    print(f"[{shard_dir.name}] done {len(done_ids) + i + 1}/{len(in_rows)} ({rate*3600:.0f} img/hr) last PSNR={buf[-1]['psnr']} cos={buf[-1]['siglip_cos']}", flush=True)
                    buf.clear()

            if buf:
                part_tmp = parts_dir / f"part_{next_part_idx:04d}.parquet.tmp"
                part_fin = parts_dir / f"part_{next_part_idx:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(buf), part_tmp, compression="zstd")
                part_tmp.rename(part_fin)
                buf.clear()
        finally:
            worker.close()

        if preview_pairs and not (shard_dir / f"{shard_dir.name}_preview.png").exists():
            make_preview_sheet(preview_pairs, shard_dir / f"{shard_dir.name}_preview.png")

    # Merge all parts into final shard parquet
    all_parts = sorted(parts_dir.glob("part_*.parquet"))
    tables = [pq.read_table(pp) for pp in all_parts]
    merged = pa.concat_tables(tables) if tables else pa.table({})
    out_pq_tmp = shard_dir / f"{shard_dir.name}.parquet.tmp"
    out_pq = shard_dir / f"{shard_dir.name}.parquet"
    pq.write_table(merged, out_pq_tmp, compression="zstd")
    out_pq_tmp.rename(out_pq)

    psnrs = merged["psnr"].to_pylist()
    coss = merged["siglip_cos"].to_pylist()
    gates = merged["passed_gate"].to_pylist()
    times = merged["time_s"].to_pylist()
    summary = {
        "shard": shard_dir.name,
        "count_total": len(psnrs),
        "count_passed": sum(1 for g in gates if g),
        "pass_rate": round(sum(1 for g in gates if g) / max(1, len(gates)), 4),
        "median_psnr": round(float(np.median(psnrs)), 2) if psnrs else 0.0,
        "median_siglip_cos": round(float(np.median(coss)), 4) if coss else 0.0,
        "median_time_s": round(float(np.median(times)), 2) if times else 0.0,
    }
    (shard_dir / f"{shard_dir.name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (shard_dir / "COMPLETE").touch()
    print("SHARD COMPLETE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
