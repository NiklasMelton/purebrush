#!/usr/bin/env bash
# Dual-Mode v3 PaintGPT Post-Training (Multi-GPU DDP):
#   Spatial PatchGAN + Global Realism Discriminator & Multi-Scale Fidelity GRPO on Nx H100.

#SBATCH --job-name=paintgpt-v3-grpo
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:4
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=03:30:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to staged source dir}
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
NGPUS=${NGPUS:-4}
INIT_CKPT=${INIT_CKPT:-$BASE/models/paintgpt-dual-v3-384-155m-sft2/checkpoint_best.pt}
RUN_ID=${RUN_ID:-paintgpt-dual-v3-384-155m-sft2-grpo}
STEPS=${STEPS:-200}
PROMPTS_PER_STEP=${PROMPTS_PER_STEP:-1}
GROUP_SIZE=${GROUP_SIZE:-6}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-6000}
LR=${LR:-2.0e-5}
DISC_LR=${DISC_LR:-2e-4}
DISC_TEMP=${DISC_TEMP:-3.0}
DISC_WARMUP_STEPS=${DISC_WARMUP_STEPS:-35}
W_FID=${W_FID:-0.45}
W_REAL=${W_REAL:-0.40}
W_TEXT=${W_TEXT:-0.15}
BETA_KL=${BETA_KL:-0.04}
SAMPLE_EVERY=${SAMPLE_EVERY:-40}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
PARQUET=$BASE/stage3_real/paintgpt_real_v3_train.parquet
IMG_BIN=$BASE/stage3_real/orig_img256.bin
IMG_IDX=$BASE/stage3_real/orig_img256_idx.parquet
OUT=$BASE/models/$RUN_ID
WORK=$BASE/work/grpo-v3-${SLURM_JOB_ID}

[[ -f "$INIT_CKPT" ]] || { echo "Missing INIT_CKPT: $INIT_CKPT" >&2; exit 66; }
mkdir -p "$OUT" "$WORK"
trap 'rm -rf -- "$WORK"' EXIT

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Dual-Mode v3 Visual-Fidelity + PatchGAN Discriminator GRPO ($RUN_ID) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "$NGPUS" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="$NGPUS")
else
  LAUNCHER=(python)
fi

run "${LAUNCHER[@]}" "$SRC/paintgpt/posttrain_grpo_dual_v3.py" \
  --init-ckpt "$INIT_CKPT" \
  --parquet "$PARQUET" \
  --img-bin "$IMG_BIN" \
  --img-idx "$IMG_IDX" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --tmp-dir "$WORK" \
  --steps "$STEPS" \
  --prompts-per-step "$PROMPTS_PER_STEP" \
  --group-size "$GROUP_SIZE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --lr "$LR" \
  --disc-lr "$DISC_LR" \
  --disc-temp "$DISC_TEMP" \
  --disc-warmup-steps "$DISC_WARMUP_STEPS" \
  --w-fid "$W_FID" \
  --w-real "$W_REAL" \
  --w-text "$W_TEXT" \
  --beta-kl "$BETA_KL" \
  --sample-every "$SAMPLE_EVERY"
