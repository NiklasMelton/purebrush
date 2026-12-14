"""
Stage 2B: Preemption-safe sharded v4 Real-Artwork -> Native drawing.js GPU Inverse Renderer.
Reuses exact verified v4 pipeline from stage1_render.py + inverse_render_gpu.py with unified Stage 2 metadata.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inverse_render_gpu as v4  # noqa: E402
from stage1_render import NodeRenderWorker, make_preview_sheet, render_one_v4  # noqa: E402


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

    done_ids = set()
    for pp in sorted(parts_dir.glob("part_*.parquet")):
        try:
            done_ids.update(pq.read_table(pp, columns=["id"])["id"].to_pylist())
        except Exception as e:
            print(f"Warning: removing corrupted checkpoint {pp}: {e}", flush=True)
            pp.unlink(missing_ok=True)
    next_part_idx = len(list(parts_dir.glob("part_*.parquet")))

    in_rows = pq.read_table(args.input_parquet).to_pylist()
    todo = [r for r in in_rows if r["id"] not in done_ids]
    print(f"Stage2 Shard {shard_dir.name}: total={len(in_rows)} done={len(done_ids)} remaining={len(todo)}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_volta = (device == "cuda" and torch.cuda.get_device_capability(0)[0] < 8)
    if is_volta:
        torch.backends.cudnn.enabled = False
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
                        "id": str(r["id"]),
                        "source": str(r.get("source") or "stage2"),
                        "title": str(r.get("title") or ""),
                        "artist": str(r.get("artist") or ""),
                        "medium": str(r.get("medium") or ""),
                        "genre": str(r.get("genre") or ""),
                        "style": str(r.get("style") or ""),
                        "media_margin": float(r.get("media_margin", 0.0)),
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
                        lbl = f"{r['id'][:10]} {str(r.get('source',''))[:6]} PSNR={res['psnr']:.1f} cos={res['siglip_cos']:.3f}"
                        preview_pairs.append((pil_orig, res["final_png"], lbl))
                except Exception as e:
                    consec_err += 1
                    print(f"ERROR on {r['id']}: {e}", flush=True)
                    if consec_err >= 5:
                        raise RuntimeError(f"Aborting after {consec_err} consecutive errors; last: {e}") from e

                if len(buf) >= args.checkpoint_every:
                    p_tmp = parts_dir / f"part_{next_part_idx:04d}.parquet.tmp"
                    p_fin = parts_dir / f"part_{next_part_idx:04d}.parquet"
                    pq.write_table(pa.Table.from_pylist(buf), p_tmp, compression="zstd")
                    p_tmp.rename(p_fin)
                    next_part_idx += 1
                    elapsed = time.perf_counter() - t_start
                    rate = (i + 1) / max(1e-6, elapsed)
                    print(f"[{shard_dir.name}] sample {len(done_ids)+i+1}/{len(in_rows)} ({rate*3600:.0f} img/hr) last PSNR={buf[-1]['psnr']} cos={buf[-1]['siglip_cos']}", flush=True)
                    buf.clear()

            if buf:
                p_tmp = parts_dir / f"part_{next_part_idx:04d}.parquet.tmp"
                p_fin = parts_dir / f"part_{next_part_idx:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(buf), p_tmp, compression="zstd")
                p_tmp.rename(p_fin)
                buf.clear()
        finally:
            worker.close()

        if preview_pairs and not (shard_dir / f"{shard_dir.name}_preview.png").exists():
            make_preview_sheet(preview_pairs, shard_dir / f"{shard_dir.name}_preview.png")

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
    print("STAGE2 RENDER SHARD COMPLETE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
