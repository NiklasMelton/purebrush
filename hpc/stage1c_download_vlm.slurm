#!/usr/bin/env bash
# Stage 1C-0: Download Qwen/Qwen2.5-VL-7B-Instruct into isolated paintgpt-data/hf-home (CPU node).
#
# Submit:
#   sbatch --export=ALL,SRC=$src hpc/stage1c_download_vlm.slurm

#SBATCH --job-name=paintgpt-dl-vlm
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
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

run() {
  apptainer exec --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    -B "$SRC" \
    --env PATH="$SHARED_ENV/node/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME" \
    "$SHARED_ENV/python.sif" "$@"
}

if [[ ! -f $HF_HOME/.qwen25vl-complete ]]; then
  run python - <<'EOF'
from huggingface_hub import snapshot_download
print("Downloading Qwen/Qwen2.5-VL-7B-Instruct...", flush=True)
snapshot_download(repo_id="Qwen/Qwen2.5-VL-7B-Instruct")
print("Qwen/Qwen2.5-VL-7B-Instruct cached.", flush=True)
EOF
  touch "$HF_HOME/.qwen25vl-complete"
fi

echo "VLM cache ready: $HF_HOME/.qwen25vl-complete"
