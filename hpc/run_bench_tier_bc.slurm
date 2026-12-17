#!/usr/bin/env bash
# Benchmark Tier B (BK-SDM-Tiny + TAESD) vs Tier C (SD-Turbo + TAESD) + Det-512 native vectorizer.
# 1x V100, 4 CPUs, 1h backfill-friendly walltime (~5-8 min actual runtime).

#SBATCH --job-name=paintgpt-tierbc-bench
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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
OUT_DIR=$BASE/results_v2/bench_tier_bc

mkdir -p "$OUT_DIR"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== PaintGPT Tier B vs Tier C Benchmark @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python3 "$SRC/paintgpt/bench_tier_bc.py" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT_DIR" \
  --cpu-threads 4 \
  --vec-strokes 512

echo "=== Tier B vs Tier C Benchmark Complete ==="
