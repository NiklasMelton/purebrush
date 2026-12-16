#!/usr/bin/env bash
# Gate G0 (Matched 45M FPN-Only Painter Pilot) & Stage 2 (Full Unified 9-Ch Painter V).
# Preemption-safe (requeue): auto-resumes from checkpoint_latest.pt.

#SBATCH --job-name=paintgpt-g0
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
ARCH=${ARCH:-stroke}
NGPUS=${NGPUS:-2}
RUN_ID=${RUN_ID:-g0_${ARCH}_v1}
MAX_TRAIN_ROWS=${MAX_TRAIN_ROWS:-40000}
STEPS=${STEPS:-12000}
BATCH_PER_GPU=${BATCH_PER_GPU:-16}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-4e-4}
DETAIL_WEIGHT=${DETAIL_WEIGHT:-1.25}
N_VIS_LAYERS=${N_VIS_LAYERS:-0}
CLOSED_LOOP=${CLOSED_LOOP:-0}
AE_CKPT=${AE_CKPT:-}
CANVAS_BIN=${CANVAS_BIN:-}
CANVAS_IDX=${CANVAS_IDX:-}

SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
OUT=$BASE/models/clean_v1/$RUN_ID
mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training Painter ($RUN_ID, arch=$ARCH) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA=()
if [[ -n "$AE_CKPT" && -f "$AE_CKPT" ]]; then
  EXTRA+=(--ae-ckpt "$AE_CKPT")
fi
if [[ -n "$CANVAS_BIN" && -f "$CANVAS_BIN" && -n "$CANVAS_IDX" && -f "$CANVAS_IDX" ]]; then
  EXTRA+=(--canvas-bin "$CANVAS_BIN" --canvas-idx "$CANVAS_IDX")
fi
if [[ "$CLOSED_LOOP" == "1" ]]; then
  EXTRA+=(--closed-loop --chunk-strokes 64 --n-passes 5)
fi

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_g0_pilot.py" \
  --arch "$ARCH" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --max-train-rows "$MAX_TRAIN_ROWS" \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --detail-weight "$DETAIL_WEIGHT" \
  --n-vis-layers "$N_VIS_LAYERS" \
  --grad-checkpoint \
  --workers 3 \
  "${EXTRA[@]}"
