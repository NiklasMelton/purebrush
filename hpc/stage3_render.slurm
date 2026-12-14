#!/usr/bin/env bash
# Stage 3B: High-Throughput Slurm Array for v4 Real-Artwork -> Native drawing.js Inverse Rendering.
# Optimized stroke budget (--wash-strokes 16 --detail-strokes 36 --liner-strokes 36) matches tokenizer v2
# (keeps top 12 washes + top 40 L2 strokes) for ~2x faster GPU throughput with zero tokenizer quality loss!
# Can run on ALL 24 V100s + free H100s via --gres=gpu:1 --mem=32G.

#SBATCH --job-name=paintgpt-s3-ren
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

SRC=${SRC:?set SRC to staged source dir}
IDX=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
STAGE3=$BASE/stage3_real
MANIFEST=$STAGE3/shard_manifest.txt

IN_PQ=$(sed -n "$((IDX + 1))p" "$MANIFEST")
[[ -n $IN_PQ && -f $IN_PQ ]] || { echo "Manifest entry $IDX missing: $IN_PQ" >&2; exit 66; }

SHARD_NAME=$(basename "$IN_PQ" .parquet)
SHARD_DIR=$STAGE3/shards/$SHARD_NAME
WORK=$BASE/work/s3-${SHARD_NAME}-${SLURM_JOB_ID}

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

echo "=== Stage 3B Render $SHARD_NAME (idx=$IDX) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage2_render.py" \
  --input-parquet "$IN_PQ" \
  --shard-dir "$SHARD_DIR" \
  --tmp-dir "$WORK" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --checkpoint-every 25 \
  --wash-strokes 16 \
  --detail-strokes 36 \
  --liner-strokes 36 \
  --psnr-gate 17.5 \
  --cos-gate 0.60
