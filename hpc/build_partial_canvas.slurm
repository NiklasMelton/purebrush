#!/usr/bin/env bash
# Build Pass-2 Iterative Residual Refiner partial canvas store (225,806 paintings) on CPU node.

#SBATCH --job-name=paintgpt-partial
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
VENV=$BASE/venv
PARQUET=$BASE/stage3_real/paintgpt_real_v3_train.parquet
OUT_DIR=$BASE/stage3_real/refiner_v1

mkdir -p "$OUT_DIR"

apptainer exec --cleanenv \
  -B /mnt/stor/scratch/nmmz76 \
  -B "$SRC" \
  -B /dev/shm \
  --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
  "$SHARED_ENV/python.sif" \
  python3 "$SRC/data_pipeline/build_partial_canvas_store.py" \
    --parquet "$PARQUET" \
    --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
    --out-dir "$OUT_DIR" \
    --tmp-dir /dev/shm \
    --workers 24
