#!/usr/bin/env bash
# Install diffusers (if missing) into Mill's paintgpt venv and cache stabilityai/sd-turbo fp16 weights in hf-home/.

#SBATCH --job-name=paintgpt-sd-setup
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --comment=project=paintgpt-data
#SBATCH --output=/home/nmmz76/codex-hpc/logs/%x-%j.out
#SBATCH --error=/home/nmmz76/codex-hpc/logs/%x-%j.err

set -euo pipefail
umask 077

SHARED_ENV=/mnt/stor/scratch/nmmz76/codex/sketchpad-mill/env
BASE=/mnt/stor/scratch/nmmz76/codex/paintgpt-data
VENV=$BASE/venv
HF_HOME=$BASE/hf-home

run() {
  apptainer exec --cleanenv \
    -B /mnt/stor/scratch/nmmz76 \
    --env PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "=== Checking/installing diffusers in paintgpt venv ==="
run python -c "import diffusers; print('diffusers already installed:', diffusers.__version__)" || \
  run pip install --no-cache-dir --quiet "diffusers>=0.30.0" "accelerate>=0.30.0"

echo "=== Downloading stabilityai/sd-turbo (fp16) into $HF_HOME ==="
run python -c "
import torch
from diffusers import AutoPipelineForText2Image
pipe = AutoPipelineForText2Image.from_pretrained('stabilityai/sd-turbo', torch_dtype=torch.float16, variant='fp16')
print('SD-Turbo cached successfully:', type(pipe).__name__)
"
touch "$HF_HOME/.sd-turbo-complete"
echo "SD-Turbo setup COMPLETE!"
