#!/usr/bin/env bash
# Stage 1A: Stream & SigLIP-2 media-filter huggan/wikiart into 16 balanced input shards (12,000 paintings).
#
# Submit:
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src hpc/stage1_index.slurm

#SBATCH --job-name=paintgpt-s1-idx
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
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
HF_HOME=$BASE/hf-home
OUT=$BASE/stage1_wikiart

mkdir -p "$OUT"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME" \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Running Stage 1A WikiArt Media-Filtered Indexer (12,000 paintings -> 16 shards) ==="
run python "$SRC/data_pipeline/stage1_index.py" \
  --out-dir "$OUT" \
  --target-count 12000 \
  --num-shards 16 \
  --batch-size 96 \
  --min-media-margin 0.055

touch "$OUT/.index-complete"
echo "Stage 1A complete: $OUT"
