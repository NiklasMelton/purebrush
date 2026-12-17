#!/usr/bin/env bash
# PaintGPT v3: 4-Step Painterly + Spatial LoRA (r=32) on SD-Turbo @ 512x512.
# 2x V100-SXM2-32GB, 6 CPUs, 40G RAM, 4h walltime, preemption-safe auto-resume.

#SBATCH --job-name=paintgpt-v3-sdturbo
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
RUN_ID=${RUN_ID:-sdturbo_lora_r32_512}
STEPS=${STEPS:-6000}

SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
OUT=$BASE/models/v3/$RUN_ID
mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training PaintGPT v3 SD-Turbo LoRA ($RUN_ID) on ${NGPUS}x V100 @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train_sdturbo_lora.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --res 512 \
  --rank 32 \
  --alpha 32.0 \
  --steps "$STEPS" \
  --batch-size 8 \
  --grad-accum 2 \
  --lr 5e-5 \
  --spatial-upsample 4 \
  --eval-every 1500 \
  --workers 3

echo "=== PaintGPT v3 SD-Turbo LoRA Training Complete ==="
