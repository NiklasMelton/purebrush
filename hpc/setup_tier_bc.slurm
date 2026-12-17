#!/usr/bin/env bash
# Cache nota-ai/bk-sdm-tiny and madebyollin/taesd into Mill's hf-home/ (CPU-only, ~3 min).

#SBATCH --job-name=paintgpt-tierbc-setup
#SBATCH --partition=requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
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
    --env PYTHONUNBUFFERED=1,PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin",HF_HOME="$HF_HOME",HF_HUB_DISABLE_PROGRESS_BARS=1,TQDM_DISABLE=1 \
    "$SHARED_ENV/python.sif" "$@"
}

echo "step 1/2 | Caching nota-ai/bk-sdm-tiny..."
run python3 -c "
import torch
from diffusers import StableDiffusionPipeline
pipe = StableDiffusionPipeline.from_pretrained('nota-ai/bk-sdm-tiny', torch_dtype=torch.float16)
print('Cached BK-SDM-Tiny:', type(pipe).__name__, flush=True)
"

echo "step 2/2 | Caching madebyollin/taesd..."
run python3 -c "
import torch
from diffusers import AutoencoderTiny
vae = AutoencoderTiny.from_pretrained('madebyollin/taesd', torch_dtype=torch.float16)
print('Cached TAESD:', type(vae).__name__, flush=True)
"

echo "=== Tier B/C cache setup complete ==="
