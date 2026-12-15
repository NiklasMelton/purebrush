#!/usr/bin/env bash
# Step 0 — Data Hygiene, dHash Split, Round-Trip Fidelity Check, & CPU/GPU Latency Benchmark.
# Runs on a single V100 node (immediate start, ~15-25 min).

#SBATCH --job-name=paintgpt-step0
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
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
OUT_DIR=$BASE/stage3_real/splits

mkdir -p "$OUT_DIR"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== PaintGPT Step 0 Pre-Checks @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
lscpu | grep -E "Model name|CPU\(s\):" | head -n 4 || true

run python3 "$SRC/data_pipeline/step0_audit_and_split.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --out-dir "$OUT_DIR" \
  --val-frac 0.02 \
  --max-hamming 4 \
  --workers 8 \
  --roundtrip-samples 100

run python3 "$SRC/paintgpt/bench_step0_latency.py" \
  --audit-report "$OUT_DIR/step0_audit_report.json" \
  --out-json "$OUT_DIR/step0_latency_bench.json" \
  --cpu-threads 8

echo "=== Step 0 Complete ==="
