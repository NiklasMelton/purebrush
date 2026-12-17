#!/usr/bin/env bash
# PaintGPT v2 Tier B Trainer: Painterly + Spatial-Grounded LoRA (r=64) on BK-SDM-Tiny @ 384x384.
# 2x V100-SXM2-32GB, 6 CPUs, 40G RAM, 4h walltime (~1.5h expected for 12,000 steps).
# Preemption-safe (requeue): atomic checkpoint_latest.pt + auto-resume.

#SBATCH --job-name=paintgpt-v2-tierb
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
NGPUS=${NGPUS:-2}
RUN_ID=${RUN_ID:-tier_b_lora_r64_384}
STEPS=${STEPS:-12000}
BATCH_PER_GPU=${BATCH_PER_GPU:-16}
GRAD_ACCUM=${GRAD_ACCUM:-2}
LR=${LR:-1e-4}

SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
OUT=$BASE/models/v2/$RUN_ID
mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training PaintGPT v2 Tier B ($RUN_ID) on ${NGPUS}x V100 @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_tier_b_lora.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --res 384 \
  --rank 64 \
  --alpha 64.0 \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --spatial-upsample 4 \
  --eval-every 2000 \
  --workers 3

echo "=== PaintGPT v2 Tier B Training Complete ==="
