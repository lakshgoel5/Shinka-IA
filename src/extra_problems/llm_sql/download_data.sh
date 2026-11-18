#!/usr/bin/env bash
# Download the five LLM-SQL tables (~66 MB, stored gzipped as ~10 MB; same source as SkyDiscover's
# benchmarks/ADRS/llm_sql/download_dataset.sh). Cluster nodes have no internet:
# run this on a login node or copy data/raw/ over.
set -euo pipefail
cd "$(dirname "$0")"
BASE_URL="https://huggingface.co/datasets/f20180301/adrs-data/resolve/main/llm_sql/datasets"
mkdir -p data/raw
for d in movies beer BIRD PDMX products; do
  curl -sSL "${BASE_URL}/${d}.csv" | gzip -9 > "data/raw/${d}.csv.gz"
done
ls -lh data/raw
