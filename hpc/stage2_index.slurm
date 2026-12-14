#!/usr/bin/env bash
# Stage 2A: Parallel real-artwork indexers (wikiart | museums | illustrations) on V100-SXM2-32GB.
# Submit 3 jobs in parallel:
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src,INDEX_TASK=wikiart hpc/stage2_index.slurm
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src,INDEX_TASK=museums hpc/stage2_index.slurm
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src,INDEX_TASK=illustrations hpc/stage2_index.slurm

#SBATCH --job-name=paintgpt-s2-idx
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
INDEX_TASK=${INDEX_TASK:?set INDEX_TASK to wikiart|museums|illustrations}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
STAGE2=$BASE/stage2_real
mkdir -p "$STAGE2/sources" "$STAGE2/cache"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME" \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 2A Indexer: $INDEX_TASK on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "$INDEX_TASK" in
  wikiart)
    run python "$SRC/data_pipeline/stage2_index_wikiart.py" \
      --out-dir "$STAGE2/sources/wikiart_ext" \
      --exclude-dir "$BASE/stage1_wikiart/inputs" \
      --max-keep 36000 \
      --shard-size 1000 \
      --batch-size 96 \
      --min-media-margin 0.035
    ;;
  museums)
    run python "$SRC/data_pipeline/stage2_index_museums.py" \
      --out-dir "$STAGE2/sources/museums" \
      --cache-dir "$STAGE2/cache" \
      --max-cma 8000 \
      --max-nga 10000 \
      --max-mitsua 6000 \
      --shard-size 1000 \
      --batch-size 96 \
      --min-media-margin 0.045
    ;;
  illustrations)
    run python "$SRC/data_pipeline/stage2_index_illustrations.py" \
      --out-dir "$STAGE2/sources/illustrations" \
      --max-keep 8000 \
      --shard-size 1000 \
      --batch-size 96 \
      --min-media-margin 0.040
    ;;
  *)
    echo "Unknown INDEX_TASK=$INDEX_TASK" >&2
    exit 2
    ;;
esac
