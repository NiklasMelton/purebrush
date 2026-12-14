#!/usr/bin/env bash
# PaintGPT Post-Training: Original-Artwork Visual Discriminator + SigLIP 2 GRPO on H100.
# Submit:
#   sbatch --gres=gpu:H100:1 --cpus-per-task=8 --mem=48G --export=ALL,SRC=$src,INIT_CKPT=...,RUN_ID=... hpc/posttrain_grpo.slurm

#SBATCH --job-name=paintgpt-grpo
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
INIT_CKPT=${INIT_CKPT:?set INIT_CKPT to base SFT checkpoint}
RUN_ID=${RUN_ID:-paintgpt-grpo-v1}
STEPS=${STEPS:-400}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
PROMPT_PARQUET=${PROMPT_PARQUET:-$BASE/stage2_real/paintgpt_real_v2_train.parquet}
ORIG_GLOBS=${ORIG_GLOBS:-"$BASE/stage1_wikiart/inputs/shard_*.parquet,$BASE/stage2_real/sources/*/*.parquet"}
OUT=$BASE/models/$RUN_ID
WORK=$BASE/work/grpo-${SLURM_JOB_ID}

mkdir -p "$OUT" "$WORK"
trap 'rm -rf -- "$WORK"' EXIT

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== PaintGPT Original-Artwork Discriminator + GRPO ($RUN_ID) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run python "$SRC/paintgpt/posttrain_grpo.py" \
  --init-ckpt "$INIT_CKPT" \
  --prompt-parquet "$PROMPT_PARQUET" \
  --orig-art-globs "$ORIG_GLOBS" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --tmp-dir "$WORK" \
  --steps "$STEPS" \
  --prompts-per-step 4 \
  --group-size 6 \
  --lr 1.5e-5 \
  --disc-lr 3e-4 \
  --w-align "${W_ALIGN:-1.0}" \
  --w-real "${W_REAL:-0.6}" \
  --beta-kl "${BETA_KL:-0.08}" \
  --sample-every "${SAMPLE_EVERY:-30}"
