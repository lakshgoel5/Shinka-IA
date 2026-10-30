#!/bin/bash
# Submit every configuration at once. Usage: bash jobs/vijay/submit_all.sh [tag ...]    (default: s0)
#   bash jobs/vijay/submit_all.sh s0 s1     # two repeats of everything (10 jobs; Pragya allows 10 running per user)
# Queue: QUEUE=high (default) | standard | debug, e.g.  QUEUE=standard bash jobs/vijay/submit_all.sh s0
# One GPU job per task; each runs 3 arms concurrently on its own vLLM. All independent, so queue order does not matter.
set -euo pipefail
cd "$(dirname "$0")/../.."
QUEUE="${QUEUE:-high}"
LOGS=/home/cse/dual/cs5231103/ahd/logs; mkdir -p "$LOGS"
for TAG in "${@:-s0}"; do
  sub() { # name walltime runs
    qsub -q "$QUEUE" -N "$1_$TAG" -o "$LOGS/job_$1_$TAG.out" -l "walltime=$2" -v "RUNS=$3,TAG=$TAG" jobs/vijay/gpu_job.pbs; }
  sub cloud  06:00:00 "cloudcast:stock cloudcast:valid cloudcast:valid_stag"
  sub circle 11:00:00 "circle_packing_rect:stock circle_packing_rect:valid circle_packing_rect:valid_nometa"
  sub heil   11:00:00 "heilbronn_triangle:stock heilbronn_triangle:valid heilbronn_triangle:valid_nometa"
  sub signal 06:00:00 "signal_processing:stock signal_processing:valid signal_processing:valid_stag"
  sub prism  06:00:00 "prism:stock prism:valid prism:valid_nometa"
done
