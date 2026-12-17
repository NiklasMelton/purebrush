# PaintGPT

**PaintGPT** is a fast, compact (~448M parameter) text-to-vector-painting system that generates layered, pure-brushstroke paintings natively in the `drawing.js` (`version: 1`) SVG/JSON format — running smoothly on local CPU, Apple Silicon (MPS), or CUDA GPUs.

## Architecture

PaintGPT uses a two-stage pipeline:

1. **Stage 1 — Visual Planner (`~447.7M` params):** A painterly, spatially grounded LoRA-merged [`nota-ai/bk-sdm-tiny`](https://huggingface.co/nota-ai/bk-sdm-tiny) UNet (`323.4M`) + CLIP text encoder (`123.1M`) + [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd) tiny decoder (`1.2M`), sampled with DPM++ 2M Karras (`12` steps at `384×384`).
2. **Stage 2 — Pure-Brushstroke Differentiable Vectorizer (`0` neural params):** A 4-stage coarse-to-fine differentiable Catmull-Rom brushstroke optimizer (`paintgpt/diff_vectorizer.py`) with a tile-parallel C++17 CPU rasterizer (`paintgpt/_diff_raster_cpu.cpp`, compiled lazily on first run). It paints ~900 layered strokes across 3 depth layers (horizon washes → mid glazes → fine feathered brushwork → micro focal liners) using focal-weighted L1 + multi-scale Sobel edge loss. An optional deterministic hybrid vectorizer (`paintgpt/plan_vectorizer.py`) is also included.
3. **Native Vector Output (`renderer/drawing.js`):** Zero-dependency `drawing.js` (`version: 1`) JSON/SVG renderer with live 1-by-1 brushstroke playback and SVG/JSON export.

## Repository Layout

- `paintgpt/web_app.py` & `web/index.html` — Local CPU Web Studio (zero web-framework dependencies) with live 1-by-1 brushstroke streaming, stroke replay, and SVG/JSON export.
- `paintgpt/generate.py` — Standalone CLI generator and minimal-pair evaluator (CPU / MPS / CUDA).
- `paintgpt/diff_vectorizer.py` — Primary 4-stage pure-brushstroke differentiable vectorizer.
- `paintgpt/_diff_raster_cpu.cpp` & `paintgpt/diff_raster_cpu.py` — Tile-parallel C++17 CPU differentiable rasterizer and PyTorch autograd bridge.
- `paintgpt/plan_vectorizer.py` — Shared background/focal helpers and optional fast hybrid vectorizer.
- `paintgpt/train_lora.py` — Optional Stage-1 rank-64 LoRA training script (pure PyTorch, exports a merged Diffusers UNet).
- `renderer/drawing.js` & `renderer/svg2drawing.mjs` — Native `version: 1` vector painting renderer and Node render worker.
- `eval/minimal_pair_prompts.json` — 24-prompt minimal-pair evaluation suite (color binding, spatial layout, count, focal detail, subject swaps).

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A C++17 compiler (`clang++` or `g++`) is recommended for fast CPU Stage-2 vectorization; if unavailable, PaintGPT falls back to PyTorch automatically.

## Weights Setup

Place the merged Stage-1 UNet weights directory at:

```text
models/paintgpt-unet/
```

Base text encoder, scheduler, and TAESD decoder weights (`nota-ai/bk-sdm-tiny` and `madebyollin/taesd`) are downloaded automatically from Hugging Face Hub on first run. You can also point to a custom weights path with `--unet-dir /path/to/paintgpt-unet`.

## Local CPU Web Studio

Launch the interactive studio (streams brushstrokes 1-by-1 as they are painted):

```bash
python3 paintgpt/web_app.py --port 7860 --cpu-threads 8
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

## CLI Usage

Generate a single vector painting (`drawing.js` JSON + Stage-1 visual plan PNG):

```bash
python3 paintgpt/generate.py \
  --prompt "A gleaming copper teapot beside two fresh lemons on a linen cloth" \
  --out-json teapot.json \
  --out-plan teapot_plan.png
```

Useful flags:
- `--device {auto,cuda,mps,cpu}` — Device selection (default: `auto`)
- `--vectorizer {diff,hybrid}` — Stage-2 vectorizer (default: `diff`, pure-brushstroke differentiable)
- `--steps 12 --cfg 7.5 --seed 2026` — Sampling controls
- `--unet-dir models/paintgpt-unet` — Path to merged Stage-1 UNet directory

Run the 24-prompt minimal-pair evaluation suite (requires Node.js for `renderer/svg2drawing.mjs`):

```bash
python3 paintgpt/generate.py \
  --eval-minimal-pairs eval/minimal_pair_prompts.json \
  --svg2drawing renderer/svg2drawing.mjs \
  --out-dir results/e2e_eval
```

## Optional: Training Stage-1 LoRA

`paintgpt/train_lora.py` trains rank-64 LoRA adapters on `nota-ai/bk-sdm-tiny` (single GPU or multi-GPU via `torchrun`) and exports a merged Diffusers UNet (`paintgpt-unet/`) with zero extra inference parameters:

```bash
torchrun --nproc_per_node=1 paintgpt/train_lora.py \
  --train-parquet /path/to/captions.parquet \
  --img-bin /path/to/images.bin \
  --img-idx /path/to/images_index.parquet \
  --split-parquet /path/to/splits.parquet \
  --minimal-pairs eval/minimal_pair_prompts.json \
  --svg2drawing renderer/svg2drawing.mjs \
  --out-dir checkpoints/paintgpt-lora
```
