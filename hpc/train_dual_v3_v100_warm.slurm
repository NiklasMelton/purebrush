#!/usr/bin/env bash
# Self-terminating 2x V100 warm-start job for Dual-Mode PaintGPT-155M (v3).
# Writes atomic checkpoint_latest.pt every 250 steps and automatically yields & exits cleanly
# the instant the queued 4x H100 job (WATCH_JOB) transitions to RUNNING (R).

#SBATCH --job-name=paintgpt-v3-v100w
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:V100-SXM2-32GB:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=36G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
RUN_ID=${RUN_ID:-paintgpt-dual-v3-155m}
WATCH_JOB=${WATCH_JOB:-}
STEPS=${STEPS:-16000}
LR=${LR:-4e-4}
WARMUP=${WARMUP:-600}
EVAL_EVERY=${EVAL_EVERY:-500}
SAMPLE_EVERY=${SAMPLE_EVERY:-1000}
SAVE_EVERY=${SAVE_EVERY:-250}
SIGLIP_CKPT=${SIGLIP_CKPT:-google/siglip2-so400m-patch14-224}
INIT_CKPT=${INIT_CKPT:-}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
PARQUET=$BASE/stage3_real/paintgpt_real_v3_train.parquet
IMG_BIN=$BASE/stage3_real/orig_img256.bin
IMG_IDX=$BASE/stage3_real/orig_img256_idx.parquet
OUT=$BASE/models/$RUN_ID
STOP_FILE=$OUT/.stop_v100

mkdir -p "$OUT"

# If H100 job is already running before we even start, exit cleanly immediately!
if [[ -n "$WATCH_JOB" ]]; then
  st=$(squeue -j "$WATCH_JOB" -h -o %t 2>/dev/null || true)
  if [[ "$st" == "R" ]]; then
    echo "H100 job $WATCH_JOB is already RUNNING; yielding immediately."
    exit 0
  fi
fi
rm -f "$STOP_FILE"

# Background watchdog: touch STOP_FILE the instant WATCH_JOB starts running
WATCHDOG_PID=""
if [[ -n "$WATCH_JOB" ]]; then
  (
    while true; do
      sleep 25
      st=$(squeue -j "$WATCH_JOB" -h -o %t 2>/dev/null || true)
      if [[ "$st" == "R" ]]; then
        echo "[watchdog] H100 job $WATCH_JOB is RUNNING -> signaling V100 clean stop!"
        touch "$STOP_FILE"
        break
      fi
    done
  ) &
  WATCHDOG_PID=$!
fi
trap '[[ -n "$WATCHDOG_PID" ]] && kill "$WATCHDOG_PID" 2>/dev/null || true' EXIT

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Warm-Start Dual-Mode PaintGPT-155M ($RUN_ID) on 2x V100 @ $(hostname) (watching H100 job $WATCH_JOB) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA_ARGS=(--siglip-ckpt "$SIGLIP_CKPT")
if [[ -n "${INIT_CKPT:-}" && -f "$INIT_CKPT" ]]; then
  EXTRA_ARGS+=(--init-ckpt "$INIT_CKPT")
fi

run torchrun --standalone --nproc_per_node=2 \
  "$SRC/paintgpt/train.py" \
  --parquet "$PARQUET" \
  --img-bin "$IMG_BIN" \
  --img-idx "$IMG_IDX" \
  --img-drop 0.20 \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --steps "$STEPS" \
  --batch-size 2 \
  --grad-accum 8 \
  --lr "$LR" \
  --warmup "$WARMUP" \
  --eval-every "$EVAL_EVERY" \
  --sample-every "$SAMPLE_EVERY" \
  --save-every "$SAVE_EVERY" \
  --num-workers 0 \
  --max-seq-len 6400 \
  --d-model 768 \
  --n-layers 18 \
  --n-heads 12 \
  --d-ff 2048 \
  --grad-checkpoint \
  --stop-file "$STOP_FILE" \
  "${EXTRA_ARGS[@]}"
