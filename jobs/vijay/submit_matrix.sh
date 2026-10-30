#!/bin/bash
# Usage: bash jobs/vijay/submit_matrix.sh "<problems>" "<arms>" [tag]
#   bash jobs/vijay/submit_matrix.sh "cloudcast signal_processing" "stock safe valid" s0
# Submits one CPU-only run_arm job per (problem, arm). Start jobs/vijay/serve.pbs first.
set -euo pipefail
cd "$(dirname "$0")/../.."
LOGS=/home/cse/dual/cs5231103/ahd/logs
for p in $1; do for a in $2; do
  qsub -N "r_${p:0:6}_$a" -o "$LOGS/run_${p}_${a}_${3:-s0}.out" -v "PROBLEM=$p,ARM=$a,TAG=${3:-s0}" jobs/vijay/run_arm.pbs
done; done
