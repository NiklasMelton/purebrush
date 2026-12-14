#!/usr/bin/env bash
# Prototype v5: Multi-Scale Hertzmann Painterly Brushstrokes + PenGPT-Style Traced Contours (CPU-only)
#
# Submit:
#   sbatch --wait --export=ALL,SRC=$src,RUN_ID=proto-v5-painterly hpc/proto_v5_painterly.slurm

#SBATCH --job-name=paintgpt-v5-proto
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --requeue
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SRC=${SRC:?set SRC to the staged source directory}
RUN_ID=${RUN_ID:-proto-v5-painterly}
SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
SAMPLES=$BASE/samples
RESULT=$BASE/results/$RUN_ID
WORK=$BASE/work/$RUN_ID-$SLURM_JOB_ID

rm -rf -- "$WORK" "$RESULT.tmp"
mkdir -p "$WORK" "$RESULT.tmp" "$BASE/results"
trap 'rm -rf -- "$WORK"' EXIT

run() {
  apptainer exec --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env NODE_PATH="$SHARED_ENV/node_modules",PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Running v5 Painterly Stroke + Traced Contour Prototype on 12 WikiArt images ==="
run python "$SRC/data_pipeline/painterly_stroke_decompose.py" \
  --in-dir "$SAMPLES/wikiart_16" \
  --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
  --out-dir "$WORK/wikiart" \
  --limit 12

cp "$WORK/wikiart/summary.json" "$RESULT.tmp/wikiart_summary.json"
cp "$WORK/wikiart/"painterly_v5_sheet_*.png "$RESULT.tmp/"

if [[ -d "$SRC/cmp1-samples" ]]; then
  echo "=== Running v5 Painterly Prototype on cmp1-samples ==="
  run python "$SRC/data_pipeline/painterly_stroke_decompose.py" \
    --in-dir "$SRC/cmp1-samples" \
    --svg2drawing "$SRC/renderer/svg2drawing.mjs" \
    --out-dir "$WORK/cmp1" \
    --limit 6
  cp "$WORK/cmp1/summary.json" "$RESULT.tmp/cmp1_summary.json"
  cp "$WORK/cmp1/painterly_v5_sheet_1.png" "$RESULT.tmp/cmp1_painterly_v5_sheet_1.png"
fi

touch "$RESULT.tmp/COMPLETE"
rm -rf -- "$RESULT"
mv "$RESULT.tmp" "$RESULT"
echo "Prototype v5 complete: $RESULT"
