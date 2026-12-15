#!/usr/bin/env bash
# Stage 1 — Train Continuous Latent Autoencoder (256x256 -> 32x32xC, C=8 or 16)
# Preemption-safe (requeue): auto-resumes from checkpoint_latest.pt.

#SBATCH --job-name=paintgpt-ae
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
NGPUS=${NGPUS:-2}
LATENT_CH=${LATENT_CH:-8}
RUN_ID=${RUN_ID:-ae_c${LATENT_CH}_v1}
STEPS=${STEPS:-15000}
BATCH_PER_GPU=${BATCH_PER_GPU:-32}
LR=${LR:-2e-4}
KL_WEIGHT=${KL_WEIGHT:-1e-6}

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

echo "=== Training LatentAE ($RUN_ID, C=$LATENT_CH) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_latent_ae.py" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --out-dir "$OUT" \
  --latent-ch "$LATENT_CH" \
  --kl-weight "$KL_WEIGHT" \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --lr "$LR" \
  --workers 3
