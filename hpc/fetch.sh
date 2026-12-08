#!/usr/bin/env bash
# Fetch a completed run's lightweight outputs from Mill into local results/.
set -euo pipefail

RUN_ID=${1:?usage: hpc/fetch.sh <run_id> [models|results]}
KIND=${2:-results}
MILL_HOST=${MILL_HOST:-nmmz76@mill.mst.edu}
MILL_KEY=${MILL_KEY:-$HOME/.ssh/id_ed25519.old}
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOCAL_OUT="$REPO_ROOT/results/$RUN_ID"
REMOTE_DIR="/mnt/stor/scratch/nmmz76/codex/paintgpt-data/$KIND/$RUN_ID"

mkdir -p "$LOCAL_OUT"
rsync -az -e "ssh -i $MILL_KEY -o BatchMode=yes" \
  --exclude '*.pt' --exclude '*.pt.tmp' --exclude '*.parquet' \
  "$MILL_HOST:$REMOTE_DIR/" "$LOCAL_OUT/"

echo "Fetched $KIND/$RUN_ID -> $LOCAL_OUT"
