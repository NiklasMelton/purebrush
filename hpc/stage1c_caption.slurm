#!/usr/bin/env bash
# Stage 1C: 16-GPU Slurm Array for Qwen2.5-VL-7B-Instruct Captioning + SigLIP 2 Render Alignment.
#
# Submit:
#   sbatch --array=0-15 --gres=gpu:1 --export=ALL,SRC=$src hpc/stage1c_caption.slurm

#SBATCH --job-name=paintgpt-s1c-cap
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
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
REN_PQ=$STAGE1/shards/shard_${SHARD_ID}/shard_${SHARD_ID}.parquet
OUT_DIR=$STAGE1/captions/shard_${SHARD_ID}

[[ -f $HF_HOME/.qwen25vl-complete && -f $IN_PQ && -f $REN_PQ ]] || {
  echo "Prerequisites missing for Stage 1C shard ${SHARD_ID}" >&2
  exit 66
}

mkdir -p "$OUT_DIR"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 1C Caption Shard ${SHARD_ID} on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage1c_caption.py" \
  --input-parquet "$IN_PQ" \
  --rendered-parquet "$REN_PQ" \
  --out-dir "$OUT_DIR" \
  --batch-size 8 \
  --checkpoint-every 32
