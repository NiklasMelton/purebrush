#!/usr/bin/env bash
# Stage 0 v2 Mill GPU Prototype (WikiArt Painterly Focus):
#   Runs upgraded Depth Anything V2 Large + Relaxed SAM 2.1 + Depth-Strata Fallback +
#   2-Stage Coarse-to-Fine CUDA drawing.js Optimizer on 12 WikiArt + 4 cmp1 scenes.
#
# Submit:
#   sbatch --gres=gpu:V100-SXM2-32GB:1 --export=ALL,SRC=$src,RUN_ID=stage0-v2 hpc/proto.slurm

#SBATCH --job-name=paintgpt-v4
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
RUN_ID=${RUN_ID:-stage0-v4}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home
SAMPLES=$BASE/samples
RESULT=$BASE/results/$RUN_ID
WORK=$BASE/work/$RUN_ID-$SLURM_JOB_ID

[[ -f $VENV/.complete && -f $HF_HOME/.models-complete && -f $SAMPLES/.samples-complete ]] || {
  echo "Setup incomplete; run setup.slurm first." >&2
  exit 66
}

rm -rf -- "$WORK" "$RESULT.tmp"
mkdir -p "$WORK" "$RESULT.tmp" "$BASE/results"
trap 'rm -rf -- "$WORK"' EXIT

{
  printf 'run_id=%s\njob=%s\nhost=%s\nstarted=%s\n' "$RUN_ID" "$SLURM_JOB_ID" "$(hostname)" "$(date --iso-8601=seconds)"
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
} >"$RESULT.tmp/job.txt"

run() {
  apptainer exec --nv --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Running Stage 0 v4 High-Fidelity WikiArt + cmp1 GPU Layered Inverse Renderer ==="
run python "$SRC/data_pipeline/inverse_render_gpu.py" \
  --wikiart-dir "$SAMPLES/wikiart_16" \
  --cmp1-dir "$SRC/cmp1-samples" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$WORK/sbr" \
  --wash-strokes 24 \
  --detail-strokes 72 \
  --liner-strokes 72

cp "$WORK/sbr/sbr_summary.json" "$RESULT.tmp/"
cp "$WORK/sbr/"*_contact_sheet_*.png "$RESULT.tmp/" 2>/dev/null || true

(cd "$RESULT.tmp" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
touch "$RESULT.tmp/COMPLETE"
rm -rf -- "$RESULT"
mv "$RESULT.tmp" "$RESULT"
echo "Stage 0 v2 complete: $RESULT"
