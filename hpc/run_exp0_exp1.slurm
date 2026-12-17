#!/usr/bin/env bash
# Exp 0 (Zero-Cost Stage-1 P Diagnostics + Synced Timing) +
# Exp 1 (Matched-Reference Deterministic Vectorizer Frontier & Native Render Gate).
# 1x V100, 4 CPUs, 1h backfill-friendly walltime.

#SBATCH --job-name=paintgpt-exp0-exp1
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:1
#SBATCH --cpus-per-task=4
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
OUT_EXP0=$BASE/results_v2/exp0
OUT_EXP1=$BASE/results_v2/exp1

PLANNER_CKPT=${PLANNER_CKPT:-$BASE/models/clean_v1/planner_dit_v1/checkpoint_best.pt}
AE_CKPT=${AE_CKPT:-$BASE/models/clean_v1/ae_c16/checkpoint_best.pt}
BPE_PATH=${BPE_PATH:-$BASE/models/clean_v1/text_encoder_v1/bpe_8k.json}

mkdir -p "$OUT_EXP0" "$OUT_EXP1"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== PaintGPT Exp 0 + Exp 1 @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "step 1/2 | Running Exp 0 (Zero-Cost Stage-1 P Diagnostics)..."
run python3 "$SRC/paintgpt/exp0_planner_diag.py" \
  --planner-ckpt "$PLANNER_CKPT" \
  --ae-ckpt "$AE_CKPT" \
  --bpe-path "$BPE_PATH" \
  --minimal-pairs "$SRC/eval/minimal_pair_prompts.json" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --out-dir "$OUT_EXP0" \
  --cpu-threads 4

echo "step 2/2 | Running Exp 1 (Matched-Reference Deterministic Vectorizer Frontier)..."
run python3 "$SRC/paintgpt/exp1_vectorizer_frontier.py" \
  --train-parquet "$BASE/stage3_real/paintgpt_real_v3_train.parquet" \
  --split-parquet "$BASE/stage3_real/splits/dhash_split_v1.parquet" \
  --img-bin "$BASE/stage3_real/orig_img256.bin" \
  --img-idx "$BASE/stage3_real/orig_img256_idx.parquet" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --plans-dir "$OUT_EXP0/plans" \
  --out-dir "$OUT_EXP1" \
  --n-val 200 \
  --budgets 128,256,512,1024

echo "=== Exp 0 + Exp 1 Complete ==="
