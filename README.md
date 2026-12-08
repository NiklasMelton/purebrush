# PaintGPT

**PaintGPT** is a fast, compact (~54M–150M parameter) autoregressive Transformer that generates colored, depth-layered vector paintings natively in the `drawing.js` (`version: 1`) format in ~1 second per painting.

## Repository Layout

- `renderer/` — Zero-dependency `drawing.js` (`version: 1`) canvas/SVG renderer and `svg2drawing.mjs` persistent Node+`sharp` render worker.
- `paintgpt/` — Core model & training package:
  - `tokenizer.py` — 768-token grammar-safe `drawing.js` tokenizer (3 depth layers, flat/5-direction gradient fills, curved strokes with weight/softness/opacity/pressure, 512 RGB colors, 0–100 coordinates, finite-state grammar mask, and coherent geometric/HSV augmentation).
  - `model.py` — Autoregressive Transformer with RoPE, SwiGLU, RMSNorm, token-level SigLIP 2 text cross-attention, KV-cache, and Classifier-Free Guidance (CFG).
  - `train.py` — Multi-GPU `torchrun` DDP training loop with Best-of-N SigLIP 2 evaluation and live contact-sheet rendering.
- `data_pipeline/` — End-to-end painting inverse-rendering & captioning pipeline:
  - `inverse_render_gpu.py` — Layered v4 GPU inverse renderer (Depth Anything V2 Large + saliency-selected SAM 2.1 Base+ + 4-mode gradient fitting + 2-round residual sub-polygons + exact Catmull-Rom CUDA `drawing.js` brushwork with pressure-controlled liners).
  - `stage1_index.py` — Media-filtered WikiArt shard indexer (SigLIP 2 painterly-media filter + balanced genres).
  - `stage1_render.py` — Preemption-safe sharded v4 inverse renderer.
  - `stage1c_caption.py` & `stage1c_merge.py` — Original-image `Qwen2.5-VL-7B-Instruct` multi-style captioning (`short` / `medium` / `detailed` + safety filter) and SigLIP 2 render-caption alignment scoring.
- `hpc/` — Slurm job scripts and `stage.sh` / `fetch.sh` helpers for Missouri S&T Mill HPC (`V100-SXM2-32GB` & `H100`).
- `docs/data_collection_report.md` — Initial data collection and inverse-rendering research report.

## Pilot Milestone (`paintgpt-pilot-v3`)

- **Dataset:** `11,602` media-filtered, safety-filtered WikiArt paintings (`paintgpt_wikiart_v1_train.parquet`), median v4 reconstruction **`22.77 dB` PSNR**, **`0.759` SigLIP 2 cosine**, captioned from originals with `Qwen2.5-VL-7B-Instruct`.
- **Model:** `54.48M` parameters (`12` layers, `d_model=512`, `8` heads, frozen SigLIP 2 token-level cross-attention).
- **Training:** `7,500` steps on `5× H100` in **13 minutes** (`val_loss = 1.9254`).
- **Inference:** `100%` valid `drawing.js` JSON via grammar-constrained KV-cached decoding (`~0.8 s` single sample, `3.36 s` Best-of-6 SigLIP 2 reranked; `0.1132` mean SigLIP 2 cos on Bird World scene prompts, up to `0.159`).
