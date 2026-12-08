# PaintGPT Data Collection Investigation & Pilot Plan

## Executive Summary

Bird World currently sits between two extremes: **PenGPT** (`54M` parameters, `50 MB`, ~`1.6s` per drawing in [painting.json](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/data/preview-paintings/0001-a-rowboat/painting.json)) produces fast but monochrome 1px sketches conditioned on a single pooled SigLIP 2 vector, while iterative **VLM painters** (`qwen4-35b-a3b`, `qwen3.8-27b`) produce rich colored, layered scenes in [drawing.js](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/public/sketchpad/drawing.js) format at **194–450s** on a Mill H100 (**3.8–13.2 min** est. on Mac) across 33–52 sequential VLM calls ([record.json](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/experiments/sketchpad/runs/cmp1-eval/record.json)).

No single raw dataset gives 100k–500k clean, ordered, multi-object paintings in `drawing.js` primitives out of the box. **A hybrid pipeline combining (1) aggressively filtered CC0/permissive SVGs (~25%–30% of pilot) with (2) depth- and SAM2-layered inverse rendering of CC0 art + stylized synthetic illustrations (~65%–70% of pilot), anchored by Bird World's own VLM paintings and amplified via Best-of-N / GRPO post-training**, is the most practical, high-yield path.

### Target Domain Profile (Observed in Repo)
Inspecting all **90** paintings in `cmp1` (`experiments/sketchpad/runs/cmp1-*/artist-final.json`) and [drawing.js](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/public/sketchpad/drawing.js#L1-L250):
- **Schema constraints:** `version: 1`, `0–100` canvas on `#fffdf6` paper, max `4096` strokes (`8192` pts/stroke), `layers = [0: background, 1: midground, 2: foreground]` rendered deterministically via [`layeredStrokes()`](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/public/sketchpad/drawing.js#L21-L24), `weights = [1, 3, 7, 20]`, `brushes = ['line', 'curved']` + `'fill'` polygons with optional `softness` (`0..1`), `opacity` (`(0,1]`), `pressure` (`curved` only), and `gradient: { to, dir }` (`down|up|left|right|out`).
- **Measured `cmp1` statistics:** median **100.5** marks/painting (max 758); median **5.5** fills, **73.0** `curved`, **1.0** `line`; median **5** points/stroke (`p95 = 21`); median **33.0** soft marks and **3.0** translucent marks.
- **PenGPT lesson ([ablate_sketch.md](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/data/pengpt/repo/docs/ablate_sketch.md), [captions.md](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/data/pengpt/repo/docs/captions.md)):** Data quality filtering (top `0.5%` of Quick, Draw!), augmentation, and multi-style VLM captions drove most gains (`43.0%` vs `9.5%` phrase match without captions). Crucially, [pengpt.tex](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/data/pengpt/repo/paper/pengpt.tex#L175) notes that a single pooled SigLIP 2 vector loses spatial bindings (*"facing left"* vs *"facing right"* cosine `0.999`)—a fatal flaw for Bird World prompts like *"a mallard duck swimming under weeping willow branches on a quiet pond"* ([model-compare-v1.txt](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/experiments/sketchpad/mill/manifests/model-compare-v1.txt)).

---

## Head-to-Head Comparison of Data Collection Methods

| Dimension | 1. Filtered Colored SVGs | 2. Layered Inverse-Rendering (SBR) | 3. Human Painting Logs / Timelapses |
| :--- | :--- | :--- | :--- |
| **Native stroke order** | Painter's order (DOM Z-order), reliable for backgrounds -> foreground; occasionally grouped awkwardly by authoring tool | Synthesized back-to-front via SAM2 + Depth ordering (`layer 0 -> 1 -> 2`); clean semantic progression | True human order in native apps (`.ibis`, `.dprec`), heavily corrupted in scraped video timelapses |
| **Aesthetic match to `drawing.js`** | **Medium:** crisp polygons & gradients, weak on soft painterly brushwork (`softness`, atmospheric washes, dappled foliage) | **High:** directly optimizes `drawing.js` fills, gradients, soft sprays, and tapered `curved` strokes | **Mixed:** anime/digital brushes (airbrush, smudge, blend modes) often map poorly to `drawing.js` |
| **Volume (Commercially Permissive)** | **~25k–60k** rich scenes after aggressive icon/diagram filtering (out of ~4M raw CC0/OSS SVGs) | **500k+ available** (Met/Rijksmuseum/AIC/CMA/BL CC0 + Apache-2.0 FLUX.1-schnell synthetic scenes) | **<5k–20k** usable; **0** large open colored vector stroke datasets exist |
| **Volume (incl. Non-Commercial)** | **+100k–180k** (`MMSVG-Illustration`, `SVGX-Core-250k`) | **+140k** (`WikiArt`, `ArtBench-10`) | ~20k raster anime PSDs (`1.6 TB`), ~294 acrylic videos |
| **Mill GPU Compute / 50k items** | **~0 GPU-hrs** for transpilation; **~5–10 GPU-hrs** for CLIP/SigLIP2 scoring & rendering | **~30–70 V100-hrs** (~2–4h wall on 24 V100s) for decomposition; **~25–40 H100-hrs** for VLM captions | Prohibitive human video curation/stabilization cost with low yield (`<10%`) |
| **Primary Failure Modes** | UI icons (90%+ of raw corpora), `clipPath`/masks, compound holes (`evenodd`), AutoTrace bloat (`>4k` shards) | Mosaic blobs if unordered (solved by SAM2+Depth); discrete `weights` snapping loss | Zoom/pan/canvas-rotate, undo flashes, hand occlusion, layer toggles, copyright/ToS |
| **Verdict** | **Secondary Pillar (~25–30% of mix)** | **Primary Pillar (~65–70% of mix)** | **Exclude from primary pipeline** (use `<500` clips only to calibrate ordering heuristics) |

---

## 1. Filtered Colored SVG Datasets (Native Vector Data)

### Corpus Survey, Licensing & Real Composition

| Corpus | Raw Size | Storage / Format | License | Scene / Illustration Yield & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| **`nyuuzyou/openclipart`** (HF) | ~175k–178,604 | HuggingFace Parquet (`svg_content`, title, tags, artist) | **CC0 1.0 (Public Domain)** | Best commercially clean illustration pool, but huge quality variance: mixed clip art, monochrome icons, and bloated AutoTrace bitmap exports. Est. **~10%–20%** (`~18k–35k`) clean multi-color scenes/objects. |
| **`starvector/svg-stack`** (HF) | 2,283,875 (2.17M train) | **3.01 GB** Parquet (`Filename`, `Svg`), avg ~1,822 StarCoder tokens | Derived from *The Stack* (permissive OSS code repos; StarVector code Apache 2.0) | Heavily dominated by web UI icons, logos, SVGs from React/Tailwind repos, badges, and charts. Rich multi-object scenes are a small tail (**~1%–3%**, `~20k–60k` raw before dedup/render filtering). |
| **`fereab/wikipedia-svg`** / Wikimedia Commons | ~1.5M–2.1M+ | HF / Commons dumps | Mixed **CC0 / PD / CC-BY / CC-BY-SA** (filter per-file license tag!) | Dominated by national flags, coats of arms, locator maps, chemical structures, and physics/math diagrams. Scenic/botanical/architectural illustrations are **<2%–5%**. |
| **`OmniSVG/MMSVG-Illustration`** (HF) | 255,412 (v2.0) | **11.8 GB** Parquet (`200×200` `picosvg`, `448×448` PNG, captions) | **CC-BY-NC-SA-4.0** (Non-Commercial ShareAlike) | Highest semantic illustration density (alongside `MMSVG-Character` anime art; contrast `MMSVG-Icon` 904k UI icons). **Incompatible with commercial weights** if strict CC0/permissive licensing is required. |
| **`xingxm/SVGX-Core-250k`** (HF) | ~250k (+ 1M SFT) | Parquet + 512×512 PNG + BLIP captions | **CC-BY-NC-4.0** (Non-Commercial) | Cleanly normalized SVGs, but non-commercial only. |
| **Noto Emoji / Twemoji / Iconify** | ~3k–4k / ~3k+ / 33k+ | GitHub SVGs | Apache 2.0 / CC BY 4.0 / Mixed OSS | Good **single-object** color anchors (animals, boats, houses, trees, food), zero full-bleed scenic backgrounds. |
| **`nyuuzyou/svgfind`** / **unDraw** | 3.65M / hundreds | HF / web | Mixed CC-PD / **No-AI Custom** | `svgfind` is overwhelmingly UI icons; **unDraw explicitly forbids AI/ML training** (must exclude). |

### SVG → `drawing.js` Transpilation Mechanics & Edge Cases

To evaluate real transpilation fidelity and failure modes, we built a prototype Node transpiler ([probe_svg_transpile.mjs](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/scratch/probe_svg_transpile.mjs)) that outputs validated `drawing.js` documents (`validateDrawing()` + `drawingSvg()`).

![Prototype SVG-to-drawing.js transpilation output](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/probe_transpiled_true.png)

- **Observed PoC result:** On a multi-primitive dusk harbor scene (`viewBox="0 0 400 300"` with `<linearGradient>`, `<radialGradient>`, nested `<g transform="translate(...) scale(...) rotate(...)">`, cubic/quadratic Béziers, elliptical arcs `A`, translucency, and strokes), transpilation took **3.61 ms** and produced **16 valid `drawing.js` marks** (12 fills, 3 `curved`, 1 `line`, 93 points, ~282 tokens).
- **Critical technical bottlenecks observed & required pipeline fixes:**
  1. **Compound paths with holes (`evenodd` / multiple `M...Z` subpaths):** `drawing.js` `<polygon>` does not support interior cutouts (e.g., crescent moons, window mullions, donut rings). Splitting subpaths naively fills holes solid. **Fix:** Pre-flatten every SVG through **`picosvg`** (`skia-pathops`), which resolves `<clipPath>`, `<use>`, strokes-to-fills, and boolean hole geometry before transpiling, or reject SVGs with complex `<mask>`/`<filter>` trees (`picosvg` drops `<mask>` and `<filter>`).
  2. **Gradient quantization:** `drawing.js` allows 2-stop gradients snapped to 5 directions (`down`, `up`, `left`, `right`, `out`). Multi-stop or diagonal SVG gradients map to their endpoint colors along the dominant axis/radial center.
  3. **Curve-aware simplification (caught visually in PoC):** Ramer-Douglas-Peucker (`eps=0.35`) turned our circle into a visible 16-gon and smoothed across a small gull arc cusp. Production transpilation should keep `eps = 0.12–0.18` on curved silhouettes and preserve sharp `A`/corner joins.
  4. **Monotonic layer assignment:** Assigning `layer: 0` to early large fills (`area > 1800` in first 40% of DOM), `layer: 1` to midground polygons, and `layer: 2` to late small shapes/thin strokes while clamping `layer[i] >= layer[i-1]` guarantees painter's order is preserved under [`layeredStrokes()`](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/public/sketchpad/drawing.js#L21-L24).

### Aggressive Scenic & Quality Filtering Funnel (PenGPT-Style)
To mirror PenGPT keeping the top `0.5%` of Quick, Draw!, run a cheap multi-stage cascade:
1. **Structural gate (CPU, 100k SVGs/min):** Drop files with `<text>`, `<image>`, `<filter>`, `<mask>`, >`400` marks or >`4,000` points after RDP, `<= 2` distinct colors (eliminates monochrome UI icons), or tiny/empty bounding box (`< 20%` canvas coverage).
2. **Chart/Map/Flag/Diagram classifier (SigLIP 2 linear probe / zero-shot, GPU):** Filter against positive prompts (*"colorful landscape illustration, scenic painting, storybook scene, still life"*) vs negative prompts (*"user interface icon, national flag, coat of arms, geographic map, diagram, flowchart, technical schematic, logo, text"*).
3. **VLM + Aesthetic Probe (PenGPT method):** Rate ~5k–10k rendered candidates with Qwen3.8-27B (1–10 on scene richness, completeness, absence of AutoTrace speckle), fit a CLIP/SigLIP 2 ridge-regression linear probe, and keep top **15%–30%** per source + **pHash / CLIP-cosine deduplication** (`cos > 0.96`).

---

## 2. Inverse-Rendering / Stroke-Based Rendering ("InkSight for Painting")

### Source Image Corpora (CC0 / Permissive vs Synthetic)

| Source | Volume | License | Visual Fit to Bird World & Required Filtering |
| :--- | :--- | :--- | :--- |
| **The Met Open Access** | **406k–492k+** images | **CC0** | Massive paintings/prints/watercolors subset via CSV + REST API; must filter by `Classification`/`Object Name` (`Paintings`, `Drawings`, `Prints`) to exclude photos of vases, armor, coins, and furniture. |
| **Rijksmuseum** | **111k+** records/images | **CC0** / PD Mark | Strong landscapes, seascapes, cottages, still lifes, and Dutch prints. |
| **NGA / AIC / Cleveland (CMA)** | **60k+ / 50k+ / 37k+** | **CC0** | High-resolution paintings and works on paper via public APIs/GitHub dumps. |
| **Smithsonian Open Access** | **5.2M+** items | **CC0** | Huge breadth (American Art Museum, Freer-Sackler); requires strong domain/CLIP filtering. |
| **`biglam/british-library-book-images` + LoC / Gutenberg Plates** | **1M+** PD images | **Public Domain** | Goldmine for vintage **storybook illustrations** (Rackham, Wyeth, Pyle, botanicals, fairy tales); filter out monochrome title-page ornaments and grayscale engravings via color-saturation + VLM/CLIP probe. |
| **WikiArt / ArtBench-10** | **81,444** / **60,000** | **Non-commercial / Research** | Best dense fine-art categorization (27 styles, landscapes/portraits/still lifes), usable for research/ablation runs; exclude if releasing commercially strict weights. |
| **Synthetic Stylized Illustrations (`FLUX.1-schnell` / `SDXL`)** | On-demand (**50k–150k+**) | **Apache 2.0** (`FLUX.1-schnell`) / **Open RAIL++-M** (`SDXL`) | **Highest signal-to-compute ratio:** Generate clean gouache/storybook/flat-vector-style scenes from structured multi-object prompts (matching Bird World's village tasks). Zero copyright ambiguity, clean region boundaries, and known object composition! |

### Comparison of Image-to-Stroke Decomposition Methods

| Method | Runtime / Image | Output Primitives | Fit to `drawing.js` & Failure Modes |
| :--- | :--- | :--- | :--- |
| **Paint Transformer** (Liu et al., ICCV 2021) | **~0.30s** (GPU) | Fixed textured brush rectangles | **Poor fit:** Uniform grid tiling causes block-seam artifacts (documented by Im2Oil); no `fill` polygons, gradients, or tapered Hermite `curved` strokes. |
| **Stylized Neural Painting** (Zou et al., CVPR 2021) | **~500+ s** (GPU) | Textured stroke parameters | **Too slow** at 100k scale; raster brush stamps don't map cleanly to `drawing.js` hard/soft polygons. |
| **DiffVG / LIVE** (Li 2020 / Ma 2022) | **several min** / **10–30+ min** | Arbitrary SVG Béziers | **Prohibitively slow** (>8,300 GPU-hrs for 50k images via LIVE); sequential path optimization doesn't emit `drawing.js` discrete `weights`/`softness` directly. |
| **Bézier Splatting** (NeurIPS) | **~10× faster** than DiffVG (~30× fwd / ~150× bwd open curves) | 2D Gaussian-splatted Béziers | Fast differentiable paradigm, but needs custom `drawing.js` stroke profile (Hermite taper + concentric `softness` + `fill` + `gradient`). |
| **Custom Layered PyTorch `drawing.js` Optimizer (Recommended)** | **~2–5s** on V100 / **~1–2s** on H100 | **Native `drawing.js`:** `fill` (`gradient` + `softness`) + `curved` (`weights [1,3,7,20]`, `softness`, `opacity`) | **Direct schema parity:** Zero post-hoc mismatch when `weights` and Hermite splines are baked into the differentiable forward pass. |

### Why Semantic & Depth Layer Ordering Matters (Empirical Proof-of-Concept)

We implemented a pure-PyTorch `96×96` differentiable `drawing.js` prototype ([probe_inverse_render.py](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/scratch/probe_inverse_render.py)) and validated outputs natively with [`validateDrawing()`](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/public/sketchpad/drawing.js#L64-L113) and exact `drawing.js` rasterization ([render_drawing_pil.py](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/scratch/render_drawing_pil.py)) on two real `cmp1` targets:

| Target (`400×400` eval) | Method | CPU Time (`96×96`, M3 Pro) | `drawing.js` Marks | Est. Tokens | Diff MAE | True `drawing.js` MAE | True `drawing.js` PSNR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cottage Night** (`qwen3.8-27b`) | Unordered Global (55 strokes) | 16.00s | 55 `curved` | ~770 | 0.0232 | **0.1864** | 11.41 dB |
| **Cottage Night** (`qwen3.8-27b`) | **Back-to-Front Layered** | **12.28s** | 14 `fill` + 38 `curved` (**52**) | ~974 | 0.0126 | **0.0311** (**6.0× better**) | **23.73 dB** (+12.3 dB) |
| **Sailboat** (`qwen4-35b`) | Unordered Global (55 strokes) | 16.02s | 55 `curved` | ~770 | 0.0196 | **0.1037** | 15.23 dB |
| **Sailboat** (`qwen4-35b`) | **Back-to-Front Layered** | **11.40s** | 14 `fill` + 37 `curved` (**51**) | ~922 | 0.0147 | **0.0303** (**3.4× better**) | **21.23 dB** (+6.0 dB) |

![Cottage inverse-rendering comparison: Target vs Unordered vs Layered](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/cottage_compare_3panel.png)
*Left: Target painting. Center: Unordered global stroke optimization snapped to `drawing.js` (`PSNR 11.41 dB` — mosaic blob collapse). Right: Back-to-front layered decomposition (`PSNR 23.73 dB` — recognizable sky/grass horizon, cottage, glowing window, door, chimney, smoke, moon halo).*

![Sailboat inverse-rendering comparison: Target vs Unordered vs Layered](file:///Users/niklasmelton/.gemini/antigravity/brain/eba7577c-9639-4812-853a-6b2d669ed9f7/sailboat_compare_3panel.png)
*Left: Target painting. Center: Unordered global (`PSNR 15.23 dB`). Right: Back-to-front layered (`PSNR 21.23 dB`). Notice how the simple RGB-clustering PoC merged the hull and water reflections into one red block — precisely why production needs SAM2 instance masks + Depth ordering.*

### Production Semantic-Layer Pipeline Architecture & Mill HPC Estimate

```mermaid
flowchart LR
    I["Source Image (512px)"] --> D["Depth Anything V2 Small (Apache 2.0)"]
    I --> S["SAM 2 Instance Masks (Apache 2.0)"]
    D --> L0["Layer 0: Sky/Ground Gradient Fills (fill + gradient)"]
    S --> M["Sort Masks Back-to-Front by Median Depth"]
    D --> M
    M --> L1["Layer 1: Simplified Region Polygon Fills + Wide Curved Strokes"]
    L0 --> R["Compute Residual + Edge Saliency"]
    L1 --> R
    R --> L2["Layer 2: Differentiable PyTorch Curved Strokes (STE discrete weights)"]
    L0 --> J["Validated drawing.js JSON + Progressive Layer PNGs"]
    L1 --> J
    L2 --> J
```

- **Why SAM2 + Depth Anything V2 Small:** Both carry permissive **Apache 2.0** licenses (note: Depth Anything V2 Base/Large/Giant are **CC-BY-NC-4.0**, so use **Small** for permissive pipelines or Large for research-only). SAM2 separates distinct semantic objects (hull vs water reflection, duck vs reeds, window vs wall), while Depth Anything V2 enforces painter's depth order (`sky/far hills` -> `midground` -> `foreground`), eliminating mosaic overlap and cross-object bleeding.
- **Calibrating to Mill HPC Cluster (`mill.mst.edu`):**
  - Mill's free `requeue` partition houses **34 GPUs**: **1×8 H100 (80 GB)** + **6×4 V100-SXM2 (32 GB)** + **1×2 V100-PCIe (32 GB)** (`24h` limit, preemption-capable).
  - **Key workload split:** SAM2 + Depth Anything V2 Small + PyTorch `128×128` stroke optimizer uses `<6 GB` VRAM and runs natively on the **26 V100 GPUs** (which have 3.25× more units than the single H100 node!), reserving the **8× H100** node for `FLUX.1-schnell` generation, VLM captioning (`qwen3.8-27b` / `qwen3.5-9b`), and PaintGPT training.
  - **Estimated throughput (extrapolated from our `11–12s` single-CPU PoC and published H100/V100 TensorRT/PyTorch speeds):**
    - On **1× V100-32GB**: SAM2 + Depth V2 Small (~`0.5–0.9s`) + vectorized PyTorch `drawing.js` optimization (~`1.5–4.0s`) = **~2–5s/image** (~720–1,800 imgs/V100-hr).
    - **50k pilot** = **~30–70 V100-GPU-hours** (~**2–4 hours wall-clock** across 16–24 V100s using restart-safe Slurm array shards modeled on [paint.slurm](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/experiments/sketchpad/mill/paint.slurm)).
    - **250k full corpus** = **~150–350 V100-GPU-hours** (~**7–15 hours wall-clock** across 24 V100s).

---

## 3. Recorded Human Painting Logs / Timelapses

- **No large-scale (100k+) open dataset of colored vector painting strokes exists.**
  - Consumer apps (`.procreate`, `.ibis`/`.ipd`) store proprietary replay logs not released as open datasets; Krita's Recorder exports video frames; Drawpile (`.dprec`) lacks a curated public corpus.
  - Public academic datasets are small or raster-only: *Layered Temporal Dataset for Anime Drawings* (**20k PSDs**, ~`1.6 TB`, anime raster layers), *RealBrush / `pg23-ink-painting-dataset`* (**1,818** monochrome ink strokes, CC BY 4.0), *PaintStatic / PaintDynamic* (**3,165** images + **1,400** 16-frame raster clips), *Inverse Painting* (**294** acrylic landscape videos, ~27 frames avg), *StrokeDiff* (**520** oil strokes).
- **Speedpaint timelapse extraction (YouTube / Bilibili):**
  - As documented by *ProcessPainter* and *Inverse Painting* (SIGGRAPH Asia 2024), raw timelapses suffer from continuous **camera zoom/pan/canvas rotation**, **undo reversals**, **layer hiding/blending-mode flashes**, **airbrush/bucket fills**, compression artifacts, and **YouTube ToS / copyright restrictions**.
- **Recommendation:** Do **not** build a 100k+ scraping/extraction pipeline from timelapses. At most, inspect ~100–500 open timelapses manually or via stage-heuristics to tune coarse-to-fine ordering rules in Method 2.

---

## 4. Captioning, Tokenization & Post-Training Design Alignment

### Captioning & Prompt Conditioning (Fixing PenGPT's Bag-of-Words Bottleneck)
1. **Stage-Aware VLM Captions:** Render each validated `drawing.js` sample progressively (`Layer 0` -> `Layer 0+1` -> `Layer 0+1+2`), matching PenGPT's progressive-view insight, and have a VLM (`qwen3.8-27b` or `qwen3.5-9b` on Mill, ~40–131 tok/s per [summary.md](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/experiments/sketchpad/runs/cmp1-eval/summary.md)) generate **5–6 targeted caption styles** (rather than 17): `scene_short`, `scene_dense`, `objects_spatial`, `palette_mood`, `prompt_request`, and `tags` (~30–40 H100-hrs for 50k paintings using batched inference).
2. **Token-Level Cross-Attention Conditioning:** Replace PenGPT's single pooled `1152-d` SigLIP 2 vector ([vectors.py](file:///Users/niklasmelton/Documents/ChatGPT/bird-world/data/pengpt/repo/vectors.py)) with **unpooled token-level hidden states** from a compact text encoder (e.g., frozen SigLIP 2 text encoder pre-pooler `64 × 1152` or Qwen3/T5-small `64 × D`, or learned `ByteTokenizer` + pretrained text projection) cross-attended by the decoder blocks, keeping `label_drop=0.1` for Classifier-Free Guidance (`guidance=2.0`).

### Token Grammar & Sequence Budget (`drawing.js` → 1k–2.5k Tokens)
PenGPT's unit-step 8-direction grid walk (`80×80` cells) is inefficient for `fill` polygons spanning 50–100 units across the sky or large lakes (~20–30 BPE tokens per straight edge). A **Stroke-Header + Quantized Waypoint / Delta Grammar** matches `drawing.js` directly:
- **Mark Header (4–6 tokens):**
  `<MARK>` `<LAYER_0..2>` `<BRUSH_FILL | CURVED | LINE | GRAD_DIR>` `<COLOR_ID>` (`~80` named+shaded tokens or `256–512` perceptual palette bins; + `<GRAD_TO_COLOR>` if gradient) `<ATTR>` (packed `(weight, softness_bin, opacity_bin)` or omitted-default tokens).
- **Geometry Payload (2 tokens/point on a `100×100` or `128×128` grid):**
  Direct `(x, y)` or quantized `(dx, dy)` anchor waypoints (`1–20` pts/mark after RDP, optional `pressure` `0..9` only when variable width is detected).
- **Measured Budget Check:** Using our `cmp1` median (**100.5 marks**, **5 pts/mark** = ~500 points) and PoC layered decompositions (**51–52 marks**, ~310–330 points):
  - **50-stroke scene:** `50 × 5 + 320 × 2` ≈ **890 tokens**
  - **150-stroke rich painting:** `150 × 5 + 750 × 2` ≈ **2,250 tokens**
  - **250-stroke dense painting:** `250 × 5 + 1000 × 2` ≈ **3,250 tokens** (median fits cleanly in **`1,000–2,500` tokens**, giving ~`1.5–4s` generation at ~500–1,000 tok/s for an 8-bit packed `50M–150M` transformer via WASM/SIMD or Metal/CUDA).

### Post-Training Amplification via Online RL / Rejection Sampling
Inspired by *Reason-SVG* / *RA-GRPO*, `drawing.js` + `sharp`/`resvg` renders a full candidate in **~5–15 ms on CPU**, enabling rapid post-training amplification on modest SFT budgets (`50k`):
1. **Best-of-N Rejection Fine-Tuning (RFT):** Sample `N = 8–16` rollouts across 5k–10k rich multi-object Bird World prompts; enforce `validateDrawing()` + layer monotonicity; score with **SigLIP 2 prompt-image alignment + VLM/CLIP aesthetic probe + Grounded-SAM/VLM object checklist** (did *all* prompt nouns render?); fine-tune on top-1 winners.
2. **GRPO (Critic-Free Policy Gradient):** Directly optimize multi-object recall and visual clarity on hard compositional prompts (`sailboat + lake`, `mallard + willow + pond`, `pitcher + lemon + grapes + table`) using deterministic syntax validity + CLIP/SigLIP 2 + VLM reward without training a separate value network.

---

## Staged Pilot-to-Scale Roadmap

### Storage & Compute Budget Summary

| Stage | Target Volume | Composition | Mill Compute Est. | Disk Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0: Tooling & Calibration** | 2k test items | 1k SVG transpiled + 1k SBR + 1k VLM-rated calibration | ~10–15 V100-hrs + ~10 H100-hrs | `<1 GB` |
| **Stage 1: High-Signal Pilot** | **40k–50k** | **12k** Filtered SVGs (`OpenClipart` CC0 + `SVG-Stack`) + **18k** Layered SBR CC0 Art/Storybook (`Met/Rijks/AIC/BL`) + **15k** Synthetic (`FLUX.1-schnell` Apache 2.0) + **90–500** `cmp1` Bird World anchor (`:10` weight) | **~35–75 V100-hrs** (SBR + probes) + **~35–55 H100-hrs** (`FLUX.1-schnell`, VLM captions, `50M–85M` PaintGPT pilot + RFT) | **~5 GB** raw PNGs; **~50–90 MB** zstd Parquet |
| **Stage 2: Full Scale-Up** | **250k–400k** | Weighted toward Stage 1's winning source slice + targeted hard-composition synthetic data + GRPO post-training | **~180–380 V100-hrs** + **~140–220 H100-hrs** | **~25–45 GB** raw; **~300–600 MB** Parquet |

### Recommended Stage 1 Execution Order
1. **Build & benchmark both extractors first (Week 1):** Implement `svg2drawing.mjs` (backed by `picosvg` pre-flattening) and the PyTorch GPU **SAM2 + Depth Anything V2 Small + differentiable `drawing.js` optimizer**; verify true `drawing.js` PSNR `> 22 dB` and `< 5s/img` on 1× Mill V100.
2. **Generate the 45k–50k Pilot across Mill `requeue` (Week 2):** Run SBR decomposition in 1,000-image restart-safe Slurm shards on the 24 V100s while running `FLUX.1-schnell` + `qwen3.8-27b` progressive captioning on the 8 H100s.
3. **Train 50M–85M Pilot + Controlled Source Ablation (Week 3):** Train PaintGPT with token-level text cross-attention, evaluate blindly on the 6 `cmp1` prompts + held-out multi-object prompts, and test whether **Best-of-8 RFT + GRPO** closes the gap with `qwen4-35b-a3b` before investing 200+ GPU-hours into Stage 2 scaling.
