#!/usr/bin/env bash
# Copy EvoX run dirs without checkpoints/.
#
# checkpoints/ is the slow part: every checkpoint_* holds the full population
# (programs/*.json). A teammate who only needs scores and code does not need it.
# The chosen program is already in best/ and val_selected.py.
#
# Copied for every run directory:
#   best/  logs/  search/  and root files (val_selected.py, val_selection.json, ...)
#
# On the server, from anywhere:
#   bash jobs/copy_evox_essentials.sh
#   bash jobs/copy_evox_essentials.sh /path/to/outputs /path/to/teammate/outputs
#   bash jobs/copy_evox_essentials.sh --dry-run
#
# Defaults match the cluster layout. The second argument is the destination
# directory that will contain the run folders (circle_packing_rect_stock_s0, ...).
set -euo pipefail

DRY=0
if [[ "${1:-}" == "--dry-run" || "${1:-}" == "-n" ]]; then
  DRY=1
  shift
fi

SRC="${1:-/home/cse/dual/cs5231103/ahd/COL870_Research/outputs}"
DST="${2:-teammate/outputs}"

if [[ ! -d "$SRC" ]]; then
  echo "source not found: $SRC" >&2
  exit 1
fi
if ! command -v rsync >/dev/null 2>&1; then
  echo "rsync is required" >&2
  exit 1
fi

src_real="$(cd "$SRC" && pwd -P)"
mkdir -p "$DST"
dst_real="$(cd "$DST" && pwd -P)"

case "$dst_real"/ in
  "$src_real"/* | "$src_real"/)
    echo "destination is inside the source: $dst_real" >&2
    exit 1
    ;;
esac

opts=(-a --exclude 'checkpoints/')
if [[ "$DRY" -eq 1 ]]; then
  opts+=(-n --stats)
  echo "dry run: $src_real/ -> $dst_real/"
else
  opts+=(--stats)
  echo "copying $src_real/ -> $dst_real/"
fi
echo "excluding: checkpoints/"
echo

rsync "${opts[@]}" "$src_real"/ "$dst_real"/

if [[ "$DRY" -eq 0 ]]; then
  echo
  echo "done. copy size:"
  du -sh "$dst_real"
fi
