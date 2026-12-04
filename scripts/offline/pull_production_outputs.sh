#!/usr/bin/env bash
# Pull the small, analysable artifacts of a production run to a laptop mirror.
#
# Read-only on the server (rsync pulls).  Copies completion records, stage and
# analysis manifests, amendment bindings and disclosures, derived tables, figure
# files and their manifests; skips shard checkpoints, unit stores, numerical arrays,
# trajectories and logs.  Verify the mirror afterwards with
#   python scripts/offline/verify_pulled_outputs.py "$E3SSE_MIRROR"
#
# Usage:
#   E3SSE_SERVER=user@host scripts/offline/pull_production_outputs.sh [RUN_ID]
# Environment:
#   E3SSE_SERVER          ssh destination (required)
#   E3SSE_REMOTE_OUTPUTS  server outputs root (default /srv/ben/e3sse/outputs)
#   E3SSE_MIRROR          local mirror (default ~/e3sse-production-mirror)
#   E3SSE_RSYNC_OPTS      extra rsync options, e.g. "--dry-run"
# Not imported or executed by production code.

set -euo pipefail

SERVER="${E3SSE_SERVER:?set E3SSE_SERVER to the ssh destination of the production server}"
REMOTE="${E3SSE_REMOTE_OUTPUTS:-/srv/ben/e3sse/outputs}"
MIRROR="${E3SSE_MIRROR:-$HOME/e3sse-production-mirror}"
RUN_ID="${1:-13cf34602c852a9070a7}"

FILTERS=(
  --exclude='shards/' --exclude='units/' --exclude='logs/' --exclude='analysis_inputs/'
  --exclude='.run.lock' --exclude='*.tmp' --exclude='*.lock'
  --exclude='*.npy' --exclude='*.npz' --exclude='*.traj' --exclude='*.xyz'
  --exclude='*.extxyz' --exclude='*.pt' --exclude='*.pkl'
  --include='*/'
  --include='*.json' --include='*.csv' --include='*.tsv' --include='*.md' --include='*.txt'
  --include='*.pdf' --include='*.png' --include='*.svg' --include='*.html' --include='*.tex'
  --exclude='*'
)

pull() {  # <remote subdirectory>
  mkdir -p "$MIRROR/outputs/$1"
  # shellcheck disable=SC2086
  rsync -a --prune-empty-dirs --max-size=200M ${E3SSE_RSYNC_OPTS:-} "${FILTERS[@]}" \
    "$SERVER:$REMOTE/$1/" "$MIRROR/outputs/$1/"
}

pull "production/$RUN_ID"
pull "study1_softening_atlas"
printf '%s\n' "$REMOTE" > "$MIRROR/REMOTE_OUTPUTS_ROOT"
echo "mirror: $MIRROR (remote outputs root recorded in $MIRROR/REMOTE_OUTPUTS_ROOT)"
