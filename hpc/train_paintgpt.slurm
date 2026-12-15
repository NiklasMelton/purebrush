#!/usr/bin/env bash
# Train Pilot PaintGPT (~54.5M params) on 11,602 WikiArt drawing.js paintings with multi-GPU DDP.
# Preemption-safe: auto-resumes from checkpoint_latest.pt.
#
# Submit (5x H100):
#   sbatch --gres=gpu:H100:5 --cpus-per-task=15 --mem=120G --export=ALL,SRC=$src,NGPUS=5 hpc/train_paintgpt.slurm

#SBATCH --job-name=paintgpt-ddp
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=15
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
RUN_ID=${RUN_ID:-paintgpt-pilot-v1}
NGPUS=${NGPUS:-6}
BATCH_PER_GPU=${BATCH_PER_GPU:-8}
GRAD_ACCUM=${GRAD_ACCUM:-1}
STEPS=${STEPS:-6500}
SAMPLE_EVERY=${SAMPLE_EVERY:-2500}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-2560}
D_MODEL=${D_MODEL:-512}
N_LAYERS=${N_LAYERS:-12}
N_HEADS=${N_HEADS:-8}
D_FF=${D_FF:-1536}
LR=${LR:-6e-4}
WARMUP=${WARMUP:-400}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
PARQUET=${PARQUET:-$BASE/stage3_real/paintgpt_real_v3_train.parquet}
IMG_BIN=${IMG_BIN:-$BASE/stage3_real/orig_img256.bin}
IMG_IDX=${IMG_IDX:-$BASE/stage3_real/orig_img256_idx.parquet}
IMG_DROP=${IMG_DROP:-0.20}
GRAD_CKPT=${GRAD_CKPT:-1}
SIGLIP_CKPT=${SIGLIP_CKPT:-google/siglip2-so400m-patch14-224}
INIT_CKPT=${INIT_CKPT:-}
USE_PIXEL_FPN=${USE_PIXEL_FPN:-0}
DETAIL_WEIGHT=${DETAIL_WEIGHT:-1.0}
CANVAS_BIN=${CANVAS_BIN:-}
CANVAS_IDX=${CANVAS_IDX:-}
STOP_V100_JOB=${STOP_V100_JOB:-}
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-0}
EARLY_STOP_MIN_DELTA=${EARLY_STOP_MIN_DELTA:-0.001}
EARLY_STOP_MIN_STEP=${EARLY_STOP_MIN_STEP:-12000}
OUT=$BASE/models/$RUN_ID

# Allow comma-separated parquet paths
IFS=',' read -ra PQ_ARR <<< "$PARQUET"
for p in "${PQ_ARR[@]}"; do
  [[ -f $p ]] || { echo "Training parquet missing: $p" >&2; exit 66; }
done
mkdir -p "$OUT"

# Clean atomic handoff if a V100 warm-start job is still running on this OUT dir
if [[ -n "${STOP_V100_JOB:-}" ]]; then
  st=$(squeue -j "$STOP_V100_JOB" -h -o %t 2>/dev/null || true)
  if [[ "$st" == "R" || "$st" == "CG" ]]; then
    echo "[handoff] Signaling V100 warm-start job $STOP_V100_JOB via $OUT/.stop_v100 and waiting for clean exit..."
    touch "$OUT/.stop_v100"
    for _ in $(seq 1 30); do
      sleep 5
      st=$(squeue -j "$STOP_V100_JOB" -h -o %t 2>/dev/null || true)
      if [[ -z "$st" || ( "$st" != "R" && "$st" != "CG" ) ]]; then
        echo "[handoff] V100 job $STOP_V100_JOB exited cleanly."
        break
      fi
    done
    rm -f "$OUT/.stop_v100"
  fi
fi

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PYTHONUNBUFFERED=1,NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Training Pilot PaintGPT ($RUN_ID) on ${NGPUS}x GPU @ $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

EXTRA_ARGS=()
if [[ -n "${IMG_BIN:-}" && -f "$IMG_BIN" && -n "${IMG_IDX:-}" && -f "$IMG_IDX" ]]; then
  EXTRA_ARGS+=(--img-bin "$IMG_BIN" --img-idx "$IMG_IDX" --img-drop "$IMG_DROP")
fi
if [[ "${GRAD_CKPT:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--grad-checkpoint)
fi
if [[ -n "${SIGLIP_CKPT:-}" ]]; then
  EXTRA_ARGS+=(--siglip-ckpt "$SIGLIP_CKPT")
fi
if [[ -n "${INIT_CKPT:-}" && -f "$INIT_CKPT" ]]; then
  EXTRA_ARGS+=(--init-ckpt "$INIT_CKPT")
fi
if [[ "${USE_PIXEL_FPN:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--use-pixel-fpn)
fi
if [[ -n "${DETAIL_WEIGHT:-}" && "${DETAIL_WEIGHT}" != "1.0" ]]; then
  EXTRA_ARGS+=(--detail-weight "$DETAIL_WEIGHT")
fi
if [[ -n "${CANVAS_BIN:-}" && -f "$CANVAS_BIN" && -n "${CANVAS_IDX:-}" && -f "$CANVAS_IDX" ]]; then
  EXTRA_ARGS+=(--canvas-bin "$CANVAS_BIN" --canvas-idx "$CANVAS_IDX")
fi
if [[ "${EARLY_STOP_PATIENCE:-0}" != "0" ]]; then
  EXTRA_ARGS+=(--early-stop-patience "$EARLY_STOP_PATIENCE" --early-stop-min-delta "$EARLY_STOP_MIN_DELTA" --early-stop-min-step "$EARLY_STOP_MIN_STEP")
fi

run torchrun --standalone --nproc_per_node="$NGPUS" \
  "$SRC/paintgpt/train.py" \
  --parquet "$PARQUET" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$OUT" \
  --steps "$STEPS" \
  --batch-size "$BATCH_PER_GPU" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --warmup "$WARMUP" \
  --eval-every "${EVAL_EVERY:-1000}" \
  --sample-every "$SAMPLE_EVERY" \
  --save-every "${SAVE_EVERY:-1000}" \
  --num-workers "${NUM_WORKERS:-2}" \
  --max-seq-len "$MAX_SEQ_LEN" \
  --d-model "$D_MODEL" \
  --n-layers "$N_LAYERS" \
  --n-heads "$N_HEADS" \
  --d-ff "$D_FF" \
  "${EXTRA_ARGS[@]}"
