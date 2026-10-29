#!/usr/bin/env bash
# usage: run_seeds.sh <task> <search> "<seeds>" [tag]   e.g.  run_seeds.sh prism evox "0 1 2"
# Seeds run one after another (the baseline loop is sequential; run several tasks in parallel
# against the same vLLM server instead if the credit accounting allows it).
set -euo pipefail
task=$1; search=$2; seeds=$3; tag=${4:-}
for s in $seeds; do
  python "$(dirname "$0")/../run_task.py" --task "$task" --search "$search" --seed "$s" ${tag:+--tag "$tag"}
done
