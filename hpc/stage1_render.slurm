#!/usr/bin/env bash
# Stage 1B: 16-GPU Slurm Array for v4 WikiArt -> Native drawing.js Inverse Rendering (12,000 paintings).
# Preemption-safe: checkpoints every 25 images to shard_XX/parts/part_XXXX.parquet.
#
# Submit:
#   sbatch --array=0-15 --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src hpc/stage1_render.slurm

#SBATCH --job-name=paintgpt-s1-v4
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%A_%a.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%A_%a.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
SHARD_ID=$(printf "%02d" "${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}")
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
STAGE1=$BASE/stage1_wikiart
IN_PQ=$STAGE1/inputs/shard_${SHARD_ID}.parquet
SHARD_DIR=$STAGE1/shards/shard_${SHARD_ID}
WORK=$BASE/work/s1-shard${SHARD_ID}-${SLURM_JOB_ID}

[[ -f $STAGE1/.index-complete && -f $IN_PQ ]] || {
  echo "Stage 1A input shard missing: $IN_PQ" >&2
  exit 66
}

rm -rf -- "$WORK"
mkdir -p "$WORK" "$SHARD_DIR"
trap 'rm -rf -- "$WORK"' EXIT

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 1B Shard ${SHARD_ID} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage1_render.py" \
  --input-parquet "$IN_PQ" \
  --shard-dir "$SHARD_DIR" \
  --tmp-dir "$WORK" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --checkpoint-every 25 \
  --wash-strokes 24 \
  --detail-strokes 72 \
  --liner-strokes 72 \
  --psnr-gate 17.5 \
  --cos-gate 0.60
