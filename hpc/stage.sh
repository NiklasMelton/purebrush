#!/usr/bin/env bash
# Stage standalone paintgpt repo to Mill scratch source directory.
set -euo pipefail

MILL_HOST=${MILL_HOST:-nmmz76@mill.mst.edu}
MILL_KEY=${MILL_KEY:-$HOME/.ssh/id_ed25519.old}
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAMP=$(date +%Y%m%d-%H%M%S)
REMOTE_SRC=/home/nmmz76/codex-hpc/paintgpt-data/source/$STAMP

SSH_OPTS=(-i "$MILL_KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new)
ssh "${SSH_OPTS[@]}" "$MILL_HOST" "mkdir -p '$REMOTE_SRC'"

rsync -az -e "ssh ${SSH_OPTS[*]}" \
  --exclude '.git' \
  --exclude 'results/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  "$REPO_ROOT/renderer" \
  "$REPO_ROOT/paintgpt" \
  "$REPO_ROOT/data_pipeline" \
  "$REPO_ROOT/hpc" \
  "$REPO_ROOT/eval" \
  "$MILL_HOST:$REMOTE_SRC/"

echo "$REMOTE_SRC"
