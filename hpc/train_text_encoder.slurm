#!/usr/bin/env bash
# Stage 1 — Train 8k BPE + Contrastive Text Encoder T (~13.8M, 6L d=384) via InfoNCE.
# Preemption-safe (requeue): auto-resumes from checkpoint_latest.pt.

#SBATCH --job-name=paintgpt-text
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
NGPUS=${NGPUS:-2}
RUN_ID=${RUN_ID:-text_enc_v1}
STEPS=${STEPS:-12000}
BATCH_PER_GPU=${BATCH_PER_GPU:-128}
LR=${LR:-6e-4}

SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
OUT=$BASE/models/clean_v1/$RUN_ID
mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training Contrastive TextEncoder T ($RUN_ID) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_text_encoder.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --out-dir "$OUT" \
  --vocab-size 8192 \
  --max-len 96 \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --lr "$LR" \
  --workers 3
