#!/usr/bin/env bash
# Stage 1 (Gate G1) — Jointly fine-tune Text Encoder T (~14M) + Rectified-Flow DiT Planner P (~65M).
# Preemption-safe (requeue): auto-resumes from checkpoint_latest.pt.

#SBATCH --job-name=paintgpt-planner
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
NGPUS=${NGPUS:-2}
RUN_ID=${RUN_ID:-planner_dit_v1}
AE_CKPT=${AE_CKPT:?set AE_CKPT to winning AE checkpoint_best.pt}
TEXT_CKPT=${TEXT_CKPT:?set TEXT_CKPT to text_encoder_best.pt}
BPE_PATH=${BPE_PATH:?set BPE_PATH to bpe_8k.json}
STEPS=${STEPS:-40000}
BATCH_PER_GPU=${BATCH_PER_GPU:-32}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-3e-4}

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

echo "=== Training Stage-1 Planner P+T ($RUN_ID) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_planner.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --ae-ckpt "$AE_CKPT" \
  --text-ckpt "$TEXT_CKPT" \
  --bpe-path "$BPE_PATH" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --out-dir "$OUT" \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --workers 3
