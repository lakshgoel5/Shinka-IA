#!/usr/bin/env bash
# Submit the extra-task comparison: llm_sql and txn_scheduling, method (ARM=full)
# vs plain Shinka (ARM=base), one run per server folder -> 3 runs of each with 3
# folders. That is 4 jobs per folder (2 tasks x 2 arms).
#
# Each FOLDER must be a checkout of branch instance-aware that has a vLLM server
# running from it (jobs/vllm_endpoint.txt present, from jobs/serve_shared_vllm.pbs).
# Runs in different folders are independent repeats (sampling at T=0.99), so the
# folder is the "seed". Outputs: <folder>/outputs/shinka/<task>_ia_<arm>.
#
#   bash jobs/submit_extra_tasks.sh /path/to/folderA /path/to/folderB /path/to/folderC
#   PBS_PROJECT=<project> bash jobs/submit_extra_tasks.sh ...   # charge another project
#   DRY=1 bash jobs/submit_extra_tasks.sh ...                   # print, do not submit
set -euo pipefail

[ "$#" -ge 1 ] || { sed -n '2,15p' "$0"; exit 1; }

TASKS=(llm_sql txn_scheduling)
ARMS=(full base)
walltime() { case "$1" in llm_sql) echo 08:00:00 ;; *) echo 05:00:00 ;; esac; }

for dir in "$@"; do
  dir="$(cd "$dir" && pwd)"
  for f in jobs/run_shinka_shared.pbs problems/llm_sql/evaluator.py problems/txn_scheduling/evaluator.py; do
    [ -e "$dir/$f" ] || { echo "$dir: missing $f (git pull branch instance-aware there)"; exit 1; }
  done
  [ -s "$dir/jobs/vllm_endpoint.txt" ] || echo "WARNING $dir: no jobs/vllm_endpoint.txt yet (jobs wait up to 30 min for the server)"
  for t in "${TASKS[@]}"; do
    for a in "${ARMS[@]}"; do
      if [ -e "$dir/outputs/shinka/${t}_ia_${a}" ]; then
        echo "note $dir: outputs/shinka/${t}_ia_${a} exists, the job will RESUME it"
      fi
      cmd=(qsub -v "PROBLEM=$t,ARM=$a" -l "walltime=$(walltime "$t")")
      [ -n "${PBS_PROJECT:-}" ] && cmd+=(-P "$PBS_PROJECT")
      cmd+=(jobs/run_shinka_shared.pbs)
      echo "[$dir] ${cmd[*]}"
      [ -n "${DRY:-}" ] || (cd "$dir" && "${cmd[@]}")
    done
  done
done
