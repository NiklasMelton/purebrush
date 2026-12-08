#!/usr/bin/env bash
# Stage 1C Merge: Concatenate all 16 captioned shards into paintgpt_wikiart_v1_train.parquet (CPU node).
#
# Submit:
#   sbatch --dependency=afterok:<CAP_JOB_ID> --export=ALL,SRC=$src hpc/stage1c_merge.slurm

#SBATCH --job-name=paintgpt-s1c-mrg
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
STAGE1=$BASE/stage1_wikiart

run() {
  apptainer exec --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin" \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Merging 16 Captioned Shards into paintgpt_wikiart_v1_train.parquet ==="
run python "$SRC/data_pipeline/stage1c_merge.py" --stage1-dir "$STAGE1"
touch "$STAGE1/.stage1-complete"
echo "Stage 1C merge complete: $STAGE1/paintgpt_wikiart_v1_train.parquet"
