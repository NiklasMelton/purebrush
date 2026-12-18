# PureBrush

> **[Try the Live In-Browser Demo →](https://niklasmelton.github.io/purebrush/)** (100% client-side Pure Brushstrokes via WebGPU + JS, hosted from [`docs/`](docs/))

**PureBrush** is a fast, compact (~984M parameter) text-to-vector-painting and image-to-painting system that generates layered, pure-brushstroke paintings natively in the `drawing.js` (`version: 1`) SVG/JSON format — running smoothly in the browser (WebGPU), or locally on CPU, Apple Silicon (MPS), or CUDA GPUs.

## Architecture

PureBrush uses a two-stage pipeline:

1. **Stage 1 — Visual Planner (`~983.8M` params):** [`Lykon/dreamshaper-8`](https://huggingface.co/Lykon/dreamshaper-8) (SD 1.5) UNet merged with [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) 8-step LoRA (`859.5M`) + CLIP text encoder (`123.1M`) + [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd) tiny decoder (`1.2M`), sampled with `DDIM` trailing (`8` steps at `512×512`, `CFG 1.0` single-pass).
2. **Stage 2 — Pure-Brushstroke Differentiable Vectorizer (`0` neural params):** A 4-stage coarse-to-fine differentiable Catmull-Rom brushstroke optimizer (`purebrush/diff_vectorizer.py`) with a tile-parallel C++17 CPU rasterizer (`purebrush/_diff_raster_cpu.cpp`, compiled lazily on first run). It paints ~900 layered strokes across 3 depth layers (horizon washes → mid glazes → fine feathered brushwork → micro focal liners) using focal-weighted L1 + multi-scale Sobel edge loss. An optional deterministic hybrid vectorizer (`purebrush/plan_vectorizer.py`) is also included.
3. **Native Vector Output (`renderer/drawing.js`):** Zero-dependency `drawing.js` (`version: 1`) JSON/SVG renderer with live 1-by-1 brushstroke playback and SVG/JSON export.

## Repository Layout

- `purebrush/web_app.py` & `web/index.html` — Local CPU Web Studio (zero web-framework dependencies) with live 1-by-1 brushstroke streaming, stroke replay, and SVG/JSON export.
- `purebrush/generate.py` — Standalone CLI generator and minimal-pair evaluator (CPU / MPS / CUDA).
- `purebrush/diff_vectorizer.py` — Primary 4-stage pure-brushstroke differentiable vectorizer.
- `purebrush/_diff_raster_cpu.cpp` & `purebrush/diff_raster_cpu.py` — Tile-parallel C++17 CPU differentiable rasterizer and PyTorch autograd bridge.
- `purebrush/plan_vectorizer.py` — Shared background/focal helpers and optional fast hybrid vectorizer.
- `purebrush/train_lora.py` — Optional Stage-1 rank-64 LoRA training script (pure PyTorch, exports a merged Diffusers UNet).
- `renderer/drawing.js` & `renderer/svg2drawing.mjs` — Native `version: 1` vector painting renderer and Node render worker.
- `eval/minimal_pair_prompts.json` — 24-prompt minimal-pair evaluation suite (color binding, spatial layout, count, focal detail, subject swaps).

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A C++17 compiler (`clang++` or `g++`) is recommended for fast CPU Stage-2 vectorization; if unavailable, PureBrush falls back to PyTorch automatically.

## Weights Setup

Place the merged Stage-1 UNet weights directory at:

```text
models/purebrush-unet/
```

Base text encoder, scheduler, and TAESD decoder weights (`Lykon/dreamshaper-8` and `madebyollin/taesd`) are downloaded automatically from Hugging Face Hub on first run. You can also point to a custom weights path with `--unet-dir /path/to/purebrush-unet`.

## Local CPU Web Studio

Launch the interactive studio (streams brushstrokes 1-by-1 as they are painted):

```bash
python3 purebrush/web_app.py --port 7860 --cpu-threads 8
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser.

## In-Browser Demo (`docs/` for GitHub Pages)

The [`docs/`](docs/) directory contains a zero-backend static web demo that runs both Stage 1 (quantized ONNX via ONNX Runtime Web / WebGPU) and Stage 2 (pure-brushstroke differentiable vectorizer in pure JS) entirely in the visitor's browser:

1. Export the compressed Stage-1 ONNX weights (~815 MB total, Mixed Q4-Linear / INT8-Conv2d PGQ → unpacked to FP16 in browser):
   ```bash
   python3 purebrush/export_onnx.py --unet-dir models/purebrush-unet --base-model Lykon/dreamshaper-8 --out-dir models/purebrush-onnx --precision mixed_pgq
   ```
2. Test locally from the repository root:
   ```bash
   python3 -m http.server 8000
   ```
   Then open [http://127.0.0.1:8000/docs/](http://127.0.0.1:8000/docs/) (automatically loads `../models/purebrush-onnx/`).
3. For GitHub Pages: enable Pages from the `main` branch `/docs` folder, and upload the 5 model files in `models/purebrush-onnx/` (`text_encoder.onnx`, `text_encoder.onnx_data.pgq`, `taesd_decoder.onnx`, `unet.onnx`, and `unet.onnx_data.pgq`) to a public Hugging Face Hub repo (default expected URL: `https://huggingface.co/NiklasMelton/purebrush-onnx/resolve/main`, or override via `?models=<url>`).

## CLI Usage

Generate a single vector painting (`drawing.js` JSON + Stage-1 visual plan PNG):

```bash
python3 purebrush/generate.py \
  --prompt "A gleaming copper teapot beside two fresh lemons on a linen cloth" \
  --out-json teapot.json \
  --out-plan teapot_plan.png
```

Useful flags:
- `--device {auto,cuda,mps,cpu}` — Device selection (default: `auto`)
- `--vectorizer {diff,hybrid}` — Stage-2 vectorizer (default: `diff`, pure-brushstroke differentiable)
- `--steps 8 --cfg 1.0 --res 512 --seed 2026` — Sampling controls
- `--unet-dir models/purebrush-unet` — Path to merged Stage-1 UNet directory

Run the 24-prompt minimal-pair evaluation suite (requires Node.js for `renderer/svg2drawing.mjs`):

```bash
python3 purebrush/generate.py \
  --eval-minimal-pairs eval/minimal_pair_prompts.json \
  --svg2drawing renderer/svg2drawing.mjs \
  --out-dir results/e2e_eval
```

## Optional: Training Stage-1 LoRA

`purebrush/train_lora.py` trains rank-64 LoRA adapters on `nota-ai/bk-sdm-tiny` (single GPU or multi-GPU via `torchrun`) and exports a merged Diffusers UNet (`purebrush-unet/`) with zero extra inference parameters:

```bash
torchrun --nproc_per_node=1 purebrush/train_lora.py \
  --train-parquet /path/to/captions.parquet \
  --img-bin /path/to/images.bin \
  --img-idx /path/to/images_index.parquet \
  --split-parquet /path/to/splits.parquet \
  --minimal-pairs eval/minimal_pair_prompts.json \
  --svg2drawing renderer/svg2drawing.mjs \
  --out-dir checkpoints/purebrush-lora
```

## License

### Source Code — MIT License

All source code in this repository (Python CLI/studio, C++17 differentiable rasterizer, browser WebGPU/JS studio, Stage-2 pure-brushstroke differentiable vectorizer, and `drawing.js` renderer) is licensed under the **[MIT License](LICENSE)**.

The Stage-2 **Image to Paint** brushstroke vectorizer has zero neural model weights and runs 100% under the MIT License.

### Pretrained & Quantized Model Weights — Separate Upstream Licenses

The optional Stage-1 visual planner weights (downloaded from Hugging Face Hub or hosted as quantized ONNX files at `NiklasMelton/purebrush-onnx`) are governed by their respective upstream model licenses rather than the MIT code license:

| Component | Upstream Source | License |
|---|---|---|
| Stage-1 SD 1.5 UNet base, CLIP text encoder & tokenizer | [`Lykon/dreamshaper-8`](https://huggingface.co/Lykon/dreamshaper-8) | **CreativeML Open RAIL-M** (commercial & non-commercial use permitted; subject to responsible-AI use restrictions) |
| Stage-1 8-step distillation LoRA (`Hyper-SD15-8steps-lora.safetensors`) | [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) | **CreativeML Open RAIL++-M** *(SD 1.5 LoRA weights only; non-commercial FLUX weights are not used)* |
| Tiny AutoEncoder decoder (`TAESD`) | [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd) | **MIT License** |
| Optional LoRA training base (`purebrush/train_lora.py`) | [`nota-ai/bk-sdm-tiny`](https://huggingface.co/nota-ai/bk-sdm-tiny) | **CreativeML Open RAIL-M** |

Redistributions of the merged/quantized Stage-1 weights (`models/purebrush-unet` or `NiklasMelton/purebrush-onnx`) must preserve the upstream **CreativeML Open RAIL-M / RAIL++-M** use-based restrictions and attribution notices.

