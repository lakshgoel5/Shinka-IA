#!/bin/bash
# Run ONCE on the Pragya login node (needs the campus proxy for pip):
#   export http_proxy=http://proxy22.iitd.ac.in:3128 https_proxy=http://proxy22.iitd.ac.in:3128
#   bash jobs/vijay/setup_env.sh
# Creates the SkyDiscover client environment at ~/ahd/envs/skyd (separate from the vLLM env).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENVDIR="${SKYD_ENV:-$HOME/ahd/envs/skyd}"
python3 -m venv "$ENVDIR"
"$ENVDIR/bin/pip" install --upgrade pip
"$ENVDIR/bin/pip" install -r "$ROOT/requirements.txt" tokenizers
"$ENVDIR/bin/python" -c "import yaml, numpy, scipy, pandas, networkx, openai, tokenizers; print('deps ok')"
cd "$ROOT" && "$ENVDIR/bin/python" -c "import skydiscover; print('skydiscover importable from', skydiscover.__file__)"
echo "env ready: $ENVDIR"
