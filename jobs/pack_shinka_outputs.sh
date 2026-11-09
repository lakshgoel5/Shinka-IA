#!/bin/bash
# Run this on the server, from anywhere. It zips, for each Shinka baseline:
#   best/                  (extracted from the DB if the run was killed)
#   evolution_run.log
#   programs.sqlite        (consistent backup; code + scores for every program)
#   pricing_snapshot.json
# The gen_* folders are full copies of every candidate and are left out.
#
#   bash jobs/pack_shinka_outputs.sh
#
# Archive: outputs/shinka_baselines.zip
# Unpack into outputs/ so the paths match the server layout.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SUFFIX="${EXP_SUFFIX:-diverse_init}"
ARCHIVE="$ROOT/outputs/shinka_${SUFFIX}.zip"
PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY=python3

RUNS=(
  "circle_packing_rect_${SUFFIX}"
  "cloudcast_${SUFFIX}"
  "heilbronn_triangle_${SUFFIX}"
  "prism_${SUFFIX}"
  "signal_processing_${SUFFIX}"
)

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

for run in "${RUNS[@]}"; do
  src="$ROOT/outputs/shinka/$run"
  if [ ! -d "$src" ]; then
    echo "skip $run (no directory)"
    continue
  fi
  dst="$STAGE/shinka/$run"
  mkdir -p "$dst"

  for f in evolution_run.log pricing_snapshot.json prompt_budget.jsonl diverse_init.jsonl; do
    [ -f "$src/$f" ] && cp "$src/$f" "$dst/$f"
  done
  [ -d "$src/diverse_init_ideation" ] && cp -a "$src/diverse_init_ideation" "$dst/diverse_init_ideation"
  prob="${run%_${SUFFIX}}"
  [ -f "$ROOT/jobs/logs/shinka/${SUFFIX}/${prob}.log" ] && cp "$ROOT/jobs/logs/shinka/${SUFFIX}/${prob}.log" "$dst/pbs_${prob}.log"

  if [ -f "$src/programs.sqlite" ]; then
    "$PY" - "$src/programs.sqlite" "$dst/programs.sqlite" <<'PY'
import sqlite3, sys
src, dst = sys.argv[1], sys.argv[2]
s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
d = sqlite3.connect(dst)
with d:
    s.backup(d)
s.close()
d.close()
PY
  else
    echo "  $run: no programs.sqlite"
  fi

  if [ -d "$src/best" ]; then
    cp -a "$src/best" "$dst/best"
  elif [ -f "$dst/programs.sqlite" ]; then
    "$PY" - "$dst/programs.sqlite" "$dst/best" <<'PY'
import json, sqlite3, sys
from pathlib import Path
db, best = sys.argv[1], Path(sys.argv[2])
con = sqlite3.connect(db)
row = con.execute(
    "SELECT id, code, combined_score, generation FROM programs "
    "WHERE correct = 1 ORDER BY combined_score DESC, generation ASC LIMIT 1"
).fetchone()
n_total, n_ok = con.execute(
    "SELECT COUNT(*), COALESCE(SUM(correct), 0) FROM programs"
).fetchone()
con.close()
if row is None:
    print("  no correct program; best/ not written")
    raise SystemExit(0)
best.mkdir(parents=True, exist_ok=True)
(best / "best_program.py").write_text(row[1])
(best / "best_program_info.json").write_text(json.dumps({
    "id": row[0], "generation": row[3], "combined_score": row[2],
    "n_programs": n_total, "n_correct": n_ok,
}, indent=2))
print(f"  best/ extracted from DB (score {row[2]}, gen {row[3]})")
PY
  fi

  gens="$(find "$src" -maxdepth 1 -type d -name 'gen_*' | wc -l | tr -d ' ')"
  echo "$run: packed, left out $gens gen_* dirs"
done

rm -f "$ARCHIVE"
( cd "$STAGE" && zip -r -q "$ARCHIVE" shinka )
echo
echo "Wrote $ARCHIVE"
du -h "$ARCHIVE"
echo "Contents:"
unzip -l "$ARCHIVE" | tail -5
