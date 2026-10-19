#!/usr/bin/env bash
# Download the cloudcast cost/throughput profiles and the 5 training configurations
# (same source as SkyDiscover's benchmarks/ADRS/cloudcast/download_dataset.sh).
set -euo pipefail
cd "$(dirname "$0")"
BASE_URL="https://huggingface.co/datasets/f20180301/adrs-data/resolve/main/cloudcast"
mkdir -p sim/profiles data/train
wget -q -O sim/profiles/cost.csv "${BASE_URL}/profiles/cost.csv"
wget -q -O sim/profiles/throughput.csv "${BASE_URL}/profiles/throughput.csv"
for c in intra_aws intra_azure intra_gcp inter_agz inter_gaz2; do
  wget -q -O "data/train/${c}.json" "${BASE_URL}/examples/config/${c}.json"
done
ls -lh sim/profiles data/train
