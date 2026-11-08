#!/usr/bin/env bash
# Zip only what is needed to score and analyse EvoX runs.
#
# Left out: checkpoints/, DEBUG HTTP logs, and search prompt / LLM dumps.
# Those are the bulk of the ~734M copy. Kept per run:
#   best/best_program.py, best/best_program_info.json
#   val_selected.py, val_selection.json
#   search/iteration_*/metadata.json, code.py, active_code.py, labels.yaml
#   search/iteration_*/failed_attempts.json  (errors only, no prompt text)
#   logs/*.log slimmed to iteration, score, warning, and error lines
#
# On the server:
#   bash jobs/pack_evox_download.sh
#   bash jobs/pack_evox_download.sh /path/to/outputs /path/to/evox_download.zip
#
# Download evox_download.zip. Unpack it and score with:
#   python problems/<task>/evaluator.py <run>/val_selected.py --split val
#   python problems/<task>/evaluator.py <run>/best/best_program.py --split val
# <task> is the name before _stock / _valid / _valid_nometa / _valid_stag.
set -euo pipefail

SRC="${1:-/home/cse/dual/cs5231103/ahd/COL870_Research/outputs}"
ARCHIVE="/home/cse/btech/cs1230848/Sem7/COL870/project/teammate/outputs"

if [[ ! -d "$SRC" ]]; then
  echo "source not found: $SRC" >&2
  exit 1
fi

export PACK_SRC="$SRC"
export PACK_ARCHIVE="$ARCHIVE"

python3 - <<'PY'
import json, os, re, sys, zipfile
from pathlib import Path

src = Path(os.environ["PACK_SRC"]).resolve()
archive = Path(os.environ["PACK_ARCHIVE"]).resolve()
# A directory is where the copy lives, not the archive name. Writing the zip
# there and then renaming it onto that directory deletes nothing and fails.
if archive.exists() and archive.is_dir():
    archive = archive.parent / "evox_download.zip"
elif archive.suffix.lower() != ".zip":
    archive = archive.with_name(archive.name + ".zip")
if archive.exists() and archive.is_dir():
    sys.exit(f"refusing to replace directory {archive}")
partial = archive.with_name(archive.name + ".partial")

prefix = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")
debug_keep = (
    "Evaluated program",
    "Metrics:",
    "Database has",
    "Checkpoint ",
    "New best",
)

def is_run(path: Path) -> bool:
    return any((
        (path / "best").is_dir(),
        (path / "logs").is_dir(),
        (path / "search").is_dir(),
        (path / "val_selected.py").is_file(),
        (path / "val_selection.json").is_file(),
    ))

def slim_log(text: str) -> str:
    kept = []
    for line in text.splitlines():
        if not prefix.match(line):
            continue
        if " - DEBUG - " in line and not any(key in line for key in debug_keep):
            continue
        if len(line) > 4000:
            line = line[:4000] + " ...[truncated]"
        kept.append(line)
    if not kept:
        return ""
    return "\n".join(kept) + "\n"

def slim_failed(path: Path) -> str:
    data = json.loads(path.read_text(errors="replace"))
    attempts = []
    for item in data.get("failed_attempts", []):
        error = item.get("error") or ""
        attempts.append({
            "attempt_number": item.get("attempt_number"),
            "solution_iter": item.get("solution_iter"),
            "stage": item.get("stage"),
            "program_id": item.get("program_id"),
            "error": error[:500],
        })
    return json.dumps(
        {"iteration": data.get("iteration"), "failed_attempts": attempts},
        indent=2,
    )

runs = sorted(p for p in src.iterdir() if p.is_dir() and is_run(p))
if not runs:
    sys.exit(f"no run directories under {src}")

n_files = 0
raw_logs = 0
slim_logs = 0
archive.parent.mkdir(parents=True, exist_ok=True)
if partial.exists() and partial.is_file():
    partial.unlink()
with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for run in runs:
        added = 0
        best = run / "best"
        if best.is_dir():
            for f in sorted(best.iterdir()):
                if f.is_file() and f.suffix in {".py", ".json"}:
                    zf.write(f, f"{run.name}/best/{f.name}")
                    added += 1
        for name in ("val_selected.py", "val_selection.json"):
            f = run / name
            if f.is_file():
                zf.write(f, f"{run.name}/{name}")
                added += 1
        search = run / "search"
        if search.is_dir():
            for it in sorted(p for p in search.glob("iteration_*") if p.is_dir()):
                for name in ("metadata.json", "code.py", "active_code.py", "labels.yaml"):
                    f = it / name
                    if f.is_file():
                        zf.write(f, f"{run.name}/search/{it.name}/{name}")
                        added += 1
                failed = it / "failed_attempts.json"
                if failed.is_file():
                    zf.writestr(
                        f"{run.name}/search/{it.name}/failed_attempts.json",
                        slim_failed(failed),
                    )
                    added += 1
        logs = run / "logs"
        if logs.is_dir():
            for f in sorted(logs.glob("*.log")):
                raw = f.read_text(errors="replace")
                slim = slim_log(raw)
                zf.writestr(f"{run.name}/logs/{f.name}", slim)
                raw_logs += len(raw)
                slim_logs += len(slim)
                added += 1
                print(
                    f"  {run.name}/{f.name}: {len(raw)/1e6:.1f} MB -> {len(slim)/1e3:.0f} KB"
                )
        n_files += added
        print(f"{run.name}: {added} files")

os.replace(partial, archive)
print()
print(f"runs: {len(runs)}   files: {n_files}")
print(f"logs: {raw_logs/1e6:.1f} MB -> {slim_logs/1e6:.2f} MB")
print(f"wrote {archive}  ({archive.stat().st_size/1e6:.2f} MB)")
PY
