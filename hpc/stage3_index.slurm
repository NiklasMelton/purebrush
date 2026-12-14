#!/usr/bin/env bash
# Stage 3A: Parallel Real-Artwork Indexer on V100-SXM2-32GB (openbrush | wikiart_full | emoart | weart | museums_ext).
# Submit:
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --mem=32G --export=ALL,SRC=$src,SOURCE=openbrush,MAX_KEEP=50000 hpc/stage3_index.slurm

#SBATCH --job-name=paintgpt-s3-idx
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
SOURCE=${SOURCE:?set SOURCE to openbrush|wikiart_full|emoart|weart|museums_ext}
MAX_KEEP=${MAX_KEEP:-45000}
MIN_MARGIN=${MIN_MARGIN:-0.035}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
STAGE3=$BASE/stage3_real
DHASH=$STAGE3/existing_dhashes.npy
mkdir -p "$STAGE3/sources/$SOURCE"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Stage 3A Indexer: $SOURCE (max_keep=$MAX_KEEP) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/data_pipeline/stage3_index.py" \
  --source "$SOURCE" \
  --out-dir "$STAGE3/sources/$SOURCE" \
  --existing-dhash "$DHASH" \
  --max-keep "$MAX_KEEP" \
  --shard-size 1000 \
  --batch-size 96 \
  --min-media-margin "$MIN_MARGIN"
