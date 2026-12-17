#!/usr/bin/env bash
# Final PaintGPT v2 End-to-End Evaluation + Synchronized GPU & Warm 4-Thread CPU Latency Benchmark.
# 1x V100, 4 CPUs, 16G RAM, 30m backfill-friendly walltime (~3 min actual runtime).

#SBATCH --job-name=paintgpt-v2-e2e
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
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
HF_HOME=$BASE/hf-home
UNET_DIR=${UNET_DIR:-$BASE/models/v2/tier_b_lora_r64_384/unet_merged_best}
OUT_DIR=$BASE/results_v2/e2e_final_sharp

mkdir -p "$OUT_DIR"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== PaintGPT v2 Final E2E Evaluation @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python3 "$SRC/paintgpt/generate_v2.py" \
  --unet-dir "$UNET_DIR" \
  --eval-minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT_DIR" \
  --res 384 \
  --steps 12 \
  --cfg 7.5 \
  --strokes 900 \
  --cpu-threads 4

echo "=== PaintGPT v2 Final E2E Evaluation Complete ==="
