#!/usr/bin/env bash
# Stage 2C: Slurm Array for Original-Image Qwen2.5-VL-7B Captioning + SigLIP 2 Render Alignment (no safety filter).
# Reads shard path from line (SLURM_ARRAY_TASK_ID + 1) of $STAGE2/shard_manifest.txt.
# Submit:
#   sbatch --array=0-$((N-1))%24 --gres=gpu:1 --export=ALL,SRC=$src hpc/stage2_caption.slurm

#SBATCH --job-name=paintgpt-s2-cap
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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
SHARD_NAME=$(basename "$IN_PQ" .parquet)
REN_PQ=$STAGE2/shards/$SHARD_NAME/${SHARD_NAME}.parquet
OUT_DIR=$STAGE2/captions/$SHARD_NAME

[[ -f $HF_HOME/.qwen25vl-complete && -f $IN_PQ && -f $REN_PQ ]] || {
  echo "Prerequisites missing for Stage 2C $SHARD_NAME" >&2
  exit 66
}
mkdir -p "$OUT_DIR"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 2C Caption $SHARD_NAME (idx=$IDX) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage2_caption.py" \
  --input-parquet "$IN_PQ" \
  --rendered-parquet "$REN_PQ" \
  --out-dir "$OUT_DIR" \
  --batch-size 8 \
  --checkpoint-every 32
