#!/usr/bin/env bash
# Stage 2B: Slurm Array for v4 Real-Artwork -> Native drawing.js Inverse Rendering.
# Reads shard path from line (SLURM_ARRAY_TASK_ID + 1) of $STAGE2/shard_manifest.txt.
# Submit:
#   sbatch --array=0-$((N-1))%24 --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src hpc/stage2_render.slurm

#SBATCH --job-name=paintgpt-s2-ren
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%A_%a.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%A_%a.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
IDX=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
STAGE2=$BASE/stage2_real
MANIFEST=$STAGE2/shard_manifest.txt

IN_PQ=$(sed -n "$((IDX + 1))p" "$MANIFEST")
[[ -n $IN_PQ && -f $IN_PQ ]] || { echo "Manifest entry $IDX missing: $IN_PQ" >&2; exit 66; }

SHARD_NAME=$(basename "$IN_PQ" .parquet)
SHARD_DIR=$STAGE2/shards/$SHARD_NAME
WORK=$BASE/work/s2-${SHARD_NAME}-${SLURM_JOB_ID}

rm -rf -- "$WORK"
mkdir -p "$WORK" "$SHARD_DIR"
trap 'rm -rf -- "$WORK"' EXIT

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 2B Render $SHARD_NAME (idx=$IDX) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage2_render.py" \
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
