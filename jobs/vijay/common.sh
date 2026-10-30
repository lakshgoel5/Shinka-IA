# Sourced by the PBS scripts. Paths for user cs5231103 on Pragya; override by exporting before qsub -v.
AHD="${AHD:-/home/cse/dual/cs5231103/ahd}"
ROOT="${ROOT:-$AHD/COL870_Research}"
LOGS="$AHD/logs"
ENDPOINT_FILE="$AHD/endpoint.txt"
SKYD_ENV="${SKYD_ENV:-$AHD/envs/skyd}"

# vLLM environment: first env under ~/ahd/envs that has a `vllm` executable
VLLM_VENV="${VLLM_VENV:-$(for d in "$AHD"/envs/*; do [ -x "$d/bin/vllm" ] && echo "$d" && break; done)}"
# Model directory: first directory under ~/ahd/models that holds config.json (Qwen3-Coder-30B-A3B-Instruct)
MODEL="${MODEL:-$(for c in "$AHD"/models/*/config.json "$AHD"/models/*/*/config.json; do [ -f "$c" ] && dirname "$c" && break; done)}"
