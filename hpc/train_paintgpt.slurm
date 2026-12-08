#!/usr/bin/env bash
# Train Pilot PaintGPT (~54.5M params) on 11,602 WikiArt drawing.js paintings with multi-GPU DDP.
# Preemption-safe: auto-resumes from checkpoint_latest.pt.
#
# Submit (5x H100):
#   sbatch --gres=gpu:H100:5 --cpus-per-task=15 --mem=120G --export=ALL,SRC=$src,NGPUS=5 hpc/train_paintgpt.slurm

#SBATCH --job-name=paintgpt-ddp
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
RUN_ID=${RUN_ID:-paintgpt-pilot-v1}
NGPUS=${NGPUS:-5}
BATCH_PER_GPU=${BATCH_PER_GPU:-8}
GRAD_ACCUM=${GRAD_ACCUM:-1}
STEPS=${STEPS:-6500}
SAMPLE_EVERY=${SAMPLE_EVERY:-2000}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
PARQUET=$BASE/stage1_wikiart/paintgpt_wikiart_v1_train.parquet
OUT=$BASE/models/$RUN_ID

[[ -f $PARQUET ]] || { echo "Training parquet missing: $PARQUET" >&2; exit 66; }
mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training Pilot PaintGPT ($RUN_ID) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train.py" \
  --parquet "$PARQUET" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --grad-accum "$GRAD_ACCUM" \
  --lr 6e-4 \
  --warmup 400 \
  --eval-every 1000 \
  --sample-every "$SAMPLE_EVERY" \
  --save-every 2000 \
  --num-workers 2 \
  --max-seq-len 2048
