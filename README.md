# PureBrush

> **[Try the Live In-Browser Demo →](https://niklasmelton.github.io/purebrush/)** (100% client-side Pure Brushstrokes via WebGPU + JS, hosted from [`docs/`](docs/))

**PureBrush** is a fast, compact vector-painting system supporting both **Text-to-Paint** (~984M parameter Stage-1 planner + 0-parameter Stage-2 vectorizer) and **Image-to-Paint** (0 neural parameters / 0 MB download). It generates layered, pure-brushstroke paintings natively in the `drawing.js` (`version: 1`) SVG/JSON format — running 100% client-side in the browser (WebGPU + pure JS), or locally on CPU, Apple Silicon (MPS), or CUDA GPUs.

## Examples

<p align="center">
  <img src="assets/examples/t2p_fox_timelapse.gif" width="420" alt="PureBrush brushstroke timelapse — Red Fox in a snowy birch forest" />
</p>

### Text-to-Paint (Generated from Text Prompts)

Generated end-to-end (Stage 1 visual planner → Stage 2 pure-brushstroke vectorizer, `Ultra` detail preset @ 320px, rendered natively via `renderer/drawing.js`):

| | | | |
| :---: | :---: | :---: | :---: |
| ![Copper teapot](assets/examples/t2p_teapot.png) | ![Red fox](assets/examples/t2p_fox.png) | ![Blue cottage](assets/examples/t2p_cottage.png) | ![Lantern bridge](assets/examples/t2p_bridge.png) |
| *"A gleaming copper teapot beside two fresh lemons on a linen cloth"* | *"A red fox sitting in a quiet snowy birch forest"* | *"A stone cottage with a bright blue roof beside a garden path"* | *"An arched stone bridge over a misty river with a glowing warm lantern"* |

### Image-to-Paint (0 Neural Weights · Pure Brushstroke Conversion)

Converted directly from public-domain / CC0 photographs using Stage 2 alone (`Ultra` detail preset @ 320px, zero neural weights, rendered natively via `renderer/drawing.js`):

| Original Photo | PureBrush Conversion |
| :---: | :---: |
| <img src="assets/examples/i2p_pillars_orig.jpg" width="320" alt="Pillars of Creation original" /> | <img src="assets/examples/i2p_pillars.png" width="320" alt="Pillars of Creation brushstroke painting" /> |
| **Pillars of Creation** | 1,523 pure brushstrokes (`drawing.js` SVG) |
| <img src="assets/examples/i2p_kingfisher_orig.jpg" width="320" alt="Common Kingfisher original" /> | <img src="assets/examples/i2p_kingfisher.png" width="320" alt="Common Kingfisher brushstroke painting" /> |
| **Common Kingfisher** | 1,472 pure brushstrokes (`drawing.js` SVG) |
| <img src="assets/examples/i2p_rome_dusk_orig.jpg" width="320" alt="Sant'Angelo Bridge at dusk in Rome original" /> | <img src="assets/examples/i2p_rome_dusk.png" width="320" alt="Sant'Angelo Bridge at dusk in Rome brushstroke painting" /> |
| **Sant'Angelo Bridge at Dusk, Rome** | 1,542 pure brushstrokes (`drawing.js` SVG) |

<sub>
Photo credits (Public Domain / CC0):
<b>Pillars of Creation</b> — NASA / ESA / Hubble Heritage Team (2014, Public Domain);
<b>Common Kingfisher</b> — Wikimedia Commons Featured Picture (CC0 1.0);
<b>Sant'Angelo Bridge at Dusk, Rome</b> — Wikimedia Commons Featured Picture (CC0 1.0).
</sub>

## Pipeline & Architecture

PureBrush supports two workflows built around a modular two-stage pipeline:

- **Text-to-Paint:** `Text Prompt → Stage 1 (Visual Planner) → Stage 2 (Brushstroke Vectorizer) → drawing.js SVG/JSON`
- **Image-to-Paint (0 MB / 0 neural params):** `Reference Photo → Stage 2 (Brushstroke Vectorizer) → drawing.js SVG/JSON`

### Stages

1. **Stage 1 — Visual Planner (`~983.8M` params, Text-to-Paint only):** [`Lykon/dreamshaper-8`](https://huggingface.co/Lykon/dreamshaper-8) (SD 1.5) UNet merged with [`ByteDance/Hyper-SD`](https://huggingface.co/ByteDance/Hyper-SD) 8-step LoRA (`859.5M`) + CLIP text encoder (`123.1M`) + [`madebyollin/taesd`](https://huggingface.co/madebyollin/taesd) tiny decoder (`1.2M`), sampled with `DDIM` trailing (`8` steps at `512×512`, `CFG 1.0` single-pass). Bypassed completely in Image-to-Paint mode.
2. **Stage 2 — Pure-Brushstroke Differentiable Vectorizer (`0` neural params, used by both modes):** A 4-stage coarse-to-fine differentiable Catmull-Rom brushstroke optimizer (`purebrush/diff_vectorizer.py` in Python with a tile-parallel C++17 CPU rasterizer `purebrush/_diff_raster_cpu.cpp` compiled lazily on first run, and `docs/diff_vectorizer.js` in pure JS for the browser). It paints layered strokes across 3 depth layers (horizon washes → mid glazes → fine feathered brushwork → micro focal liners) using focal-weighted L1 + multi-scale Sobel edge loss. An optional deterministic hybrid vectorizer (`purebrush/plan_vectorizer.py`) is also included.
3. **Native Vector Output (`renderer/drawing.js`):** Zero-dependency `drawing.js` (`version: 1`) JSON/SVG renderer with live 1-by-1 brushstroke playback and SVG/JSON export.

## Repository Layout

- `docs/` — Zero-backend in-browser studio (`index.html`, `worker.js`, `diff_vectorizer.js`, `drawing.js`) supporting both **Text-to-Paint** (WebGPU ONNX) and **Image-to-Paint** (0 MB pure JS).
- `purebrush/web_app.py` & `web/index.html` — Local CPU Web Studio (zero web-framework dependencies) with live 1-by-1 brushstroke streaming, stroke replay, and SVG/JSON export.
- `purebrush/generate.py` — Standalone Text-to-Paint CLI generator and minimal-pair evaluator (CPU / MPS / CUDA).
- `purebrush/diff_vectorizer.py` — Primary 4-stage pure-brushstroke differentiable vectorizer (usable standalone for Python Image-to-Paint).
- `purebrush/_diff_raster_cpu.cpp` & `purebrush/diff_raster_cpu.py` — Tile-parallel C++17 CPU differentiable rasterizer and PyTorch autograd bridge.
- `purebrush/plan_vectorizer.py` — Shared background/focal helpers and optional fast hybrid vectorizer.
- `purebrush/export_onnx.py` — Exports Stage-1 weights to quantized PGQ / FP16 / INT8 / Q4 ONNX bundles for the browser.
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

## Weights Setup (Text-to-Paint Only)

> **Note:** Stage-1 weights are only required for **Text-to-Paint**. **Image-to-Paint** runs with zero neural weights.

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

The [`docs/`](docs/) directory contains a zero-backend static web studio that runs entirely in the visitor's browser with two tabs:

- **Text to Paint:** Runs Stage 1 (quantized ONNX via ONNX Runtime Web / WebGPU) followed by Stage 2 (pure-JS differentiable brushstroke vectorizer). Includes three selectable WebGPU model tiers:
  - **Small** (`~556 MB` · fastest download, Q4 UNet)
  - **Medium** (`~816 MB` · balanced quality, Mixed Q4/INT8 PGQ — Recommended)
  - **Large** (`~988 MB` · maximum fidelity, INT8 UNet & CLIP)
- **Image to Paint (`0 MB` download):** Runs Stage 2 directly on any uploaded photo (click or drag-and-drop, center-cropped to square, 100% private in-browser) with zero model download and no WebGPU required.

Both modes support selectable **Brushwork Detail** presets (**Standard** ~900 strokes, **High** ~1,240 strokes, **Ultra** ~1,650 strokes @ 320px), live brushstroke playback, and SVG/JSON export.

To export Stage-1 ONNX weights and test locally:

1. Export the compressed Stage-1 ONNX weights (use `--precision mixed_pgq` for Medium, `q4` for Small, or `int8` for Large):
   ```bash
   python3 purebrush/export_onnx.py --unet-dir models/purebrush-unet --base-model Lykon/dreamshaper-8 --out-dir models/purebrush-onnx --precision mixed_pgq
   ```
2. Test locally from the repository root:
   ```bash
   python3 -m http.server 8000
   ```
   Then open [http://127.0.0.1:8000/docs/](http://127.0.0.1:8000/docs/) (automatically loads `../models/purebrush-onnx/` for Text-to-Paint, while Image-to-Paint works immediately with no weights).
3. For GitHub Pages: enable Pages from the `main` branch `/docs` folder, and upload the exported ONNX/PGQ model files and `manifest.json` from `models/purebrush-onnx/` to a public Hugging Face Hub repo (default expected URL: `https://huggingface.co/NiklasMelton/purebrush-onnx/resolve/main`, or override via `?models=<url>`).

## CLI & Python Usage

### Text-to-Paint (CLI)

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

### Image-to-Paint (Python, 0 Neural Weights)

Vectorize any local image directly into a `drawing.js` (`version: 1`) painting using Stage 2 alone:

```python
import json
import numpy as np
from PIL import Image
import torch
from purebrush.diff_vectorizer import DiffVectorizerConfig, vectorize_image_diff

img = np.asarray(Image.open("photo.jpg").convert("RGB"), dtype=np.float32) / 255.0
doc, stats = vectorize_image_diff(img, device=torch.device("cpu"), cfg=DiffVectorizerConfig())
with open("painting.json", "w") as f:
    json.dump(doc, f)
print(stats)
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

