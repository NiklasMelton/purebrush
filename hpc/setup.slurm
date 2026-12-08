#!/usr/bin/env bash
# Stage 0 Mill setup for PaintGPT data prototype (runs on a CPU node; zero GPU wait).
# Reuses read-only python.sif, node, and sharp from sketchpad-mill/env; builds an isolated
# PyTorch CUDA 12.1 (V100 sm_70 + H100 sm_90) venv + HF cache + small sample slices in
# /mnt/stor/scratch/nmmz76/codex/paintgpt-data/.
#
# Submit:
#   sbatch --export=ALL,SRC=$src hpc/setup.slurm

#SBATCH --job-name=paintgpt-setup
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
SAMPLES=$BASE/samples
OUT=$BASE/setup-$SLURM_JOB_ID

mkdir -p "$BASE" "$HF_HOME" "$SAMPLES" "$OUT"
[[ -s $SHARED_ENV/python.sif && -x $SHARED_ENV/node/bin/node && -f $SHARED_ENV/node_modules/sharp/package.json ]] || {
  echo "Shared sketchpad-mill container/node/sharp missing at $SHARED_ENV" >&2
  exit 66
}

module purge
hostname >"$OUT/host.txt"

run() {
  apptainer exec --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME" \
    "$SHARED_ENV/python.sif" "$@"
}

# 1. Build PyTorch CUDA 12.4 venv (torch 2.6.0 supports transformers 5.x + V100 sm_70 + H100 sm_90)
if [[ ! -f $VENV/.complete-cu124 ]]; then
  if [[ ! -x $VENV/bin/python ]]; then
    run python3 -m venv "$VENV"
    run python -m pip install --no-cache-dir -q --upgrade pip
  fi
  run python -m pip install --no-cache-dir \
    "transformers>=4.49.0" \
    "accelerate>=1.0.0" \
    "huggingface_hub>=0.27.0" \
    "datasets>=3.0.0" \
    "pyarrow>=18.0.0" \
    "pillow>=10.0.0" \
    "numpy>=1.26.0,<2.3" \
    "scipy>=1.13.0" \
    "opencv-python-headless>=4.10.0" \
    "picosvg>=0.22.0" \
    "skia-pathops>=0.8.0" \
    "timm>=1.0.0" \
    "sentencepiece" \
    "protobuf" \
    "zstandard" \
    "tqdm"
  # Re-pin PyTorch 2.6.0+cu124 so V100 (sm_70) and transformers 5.x are both supported
  run python -m pip uninstall -y torch torchvision
  run python -m pip install --no-cache-dir \
    "torch==2.6.0" "torchvision==0.21.0" \
    --index-url https://download.pytorch.org/whl/cu124
  run python -c "import torch, transformers, datasets, cv2, picosvg, pathops, zstandard; assert transformers.utils.is_torch_available(), 'transformers disabled torch'; print('imports OK:', torch.__version__, transformers.__version__)"
  touch "$VENV/.complete" "$VENV/.complete-cu124"
fi

# 2. Pre-download models (SAM 2.1 Base+, Depth Anything V2 Large [NC research], SigLIP 2)
if [[ ! -f $HF_HOME/.models-complete ]]; then
  run python - <<'EOF'
from huggingface_hub import snapshot_download
models = [
    "facebook/sam2.1-hiera-base-plus",
    "depth-anything/Depth-Anything-V2-Large-hf",
    "google/siglip2-so400m-patch14-224",
]
for repo in models:
    print(f"Downloading {repo}...", flush=True)
    snapshot_download(repo_id=repo)
print("All models cached.", flush=True)
EOF
  touch "$HF_HOME/.models-complete"
fi

# 3. Stream & cache small Stage 0 sample packs (200 MMSVG-Illustration, 200 OpenClipart, 20 WikiArt scenic paintings)
if [[ ! -f $SAMPLES/.samples-complete ]]; then
  run python - "$SAMPLES" <<'EOF'
import json, sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

out = Path(sys.argv[1])

# 3a. OmniSVG/MMSVG-Illustration (200 samples, CC-BY-NC-SA-4.0)
mmsvg_path = out / "mmsvg_200.parquet"
if not mmsvg_path.exists():
    print("Streaming OmniSVG/MMSVG-Illustration (200)...", flush=True)
    ds = load_dataset("OmniSVG/MMSVG-Illustration", split="train", streaming=True)
    rows = []
    for r in ds:
        svg = r.get("svg") or ""
        if "<svg" in svg:
            rows.append({
                "id": str(r.get("id", len(rows))),
                "svg": svg,
                "description": str(r.get("description") or ""),
                "detail": str(r.get("detail") or ""),
            })
        if len(rows) >= 200:
            break
    pq.write_table(pa.Table.from_pylist(rows), mmsvg_path)
    print(f"Saved {len(rows)} rows -> {mmsvg_path}", flush=True)

# 3b. nyuuzyou/openclipart (200 samples, CC0)
oc_path = out / "openclipart_200.parquet"
if not oc_path.exists():
    print("Streaming nyuuzyou/openclipart (200)...", flush=True)
    ds = load_dataset("nyuuzyou/openclipart", split="train", streaming=True)
    rows = []
    for r in ds:
        svg = r.get("svg_content") or r.get("svg") or ""
        if "<svg" in svg:
            rows.append({
                "id": str(r.get("title") or len(rows)),
                "svg": svg,
                "description": str(r.get("description") or r.get("title") or ""),
            })
        if len(rows) >= 200:
            break
    pq.write_table(pa.Table.from_pylist(rows), oc_path)
    print(f"Saved {len(rows)} rows -> {oc_path}", flush=True)

# 3c. huggan/wikiart (16 diverse scenic paintings: landscapes, cityscapes, marinas, still lifes)
wa_dir = out / "wikiart_16"
wa_dir.mkdir(parents=True, exist_ok=True)
wa_meta = wa_dir / "meta.json"
if not wa_meta.exists():
    print("Streaming huggan/wikiart (16 scenic paintings)...", flush=True)
    ds = load_dataset("huggan/wikiart", split="train", streaming=True)
    genre_names = ds.features["genre"].names if hasattr(ds.features.get("genre"), "names") else []
    style_names = ds.features["style"].names if hasattr(ds.features.get("style"), "names") else []
    want = {"landscape", "cityscape", "still_life"}
    per_genre = {}
    meta = []
    for idx, r in enumerate(ds):
        if idx > 5000:
            break
        g_id = r.get("genre")
        g_name = genre_names[g_id] if (isinstance(g_id, int) and g_id < len(genre_names)) else str(g_id)
        if want and g_name not in want:
            continue
        if per_genre.get(g_name, 0) >= 6:
            continue
        img = r["image"].convert("RGB")
        # Resize to 512 max side for fast, clean Stage 0 benchmarking
        img.thumbnail((512, 512))
        s_id = r.get("style")
        s_name = style_names[s_id] if (isinstance(s_id, int) and s_id < len(style_names)) else str(s_id)
        fname = f"wa_{len(meta):02d}_{g_name}.png"
        img.save(wa_dir / fname)
        meta.append({"file": fname, "genre": g_name, "style": s_name, "stream_idx": idx})
        per_genre[g_name] = per_genre.get(g_name, 0) + 1
        if len(meta) >= 16:
            break
    wa_meta.write_text(json.dumps(meta, indent=2))
    print(f"Saved {len(meta)} WikiArt paintings -> {wa_dir}", flush=True)
EOF
  touch "$SAMPLES/.samples-complete"
fi

echo "paintgpt-data setup complete: $OUT"
