#!/usr/bin/env bash
# Serve the FIXED generator on a GPU node. UNTESTED locally (needs ~61 GB of GPU memory for BF16 weights).
# Protocol: Qwen3-Coder-30B-A3B-Instruct, BF16, context 16384. Sampling params (temp 0.99, top-p 0.95,
# max_tokens 8000) are sent by the client from each problem's config.yaml.
#
# TWO THINGS TO VERIFY ON THE CLUSTER (reproducibility traps):
#  1. --generation-config vllm : without it vLLM may silently apply the model repo's generation_config.json
#     defaults (e.g. top_k / repetition_penalty) to every request, which would deviate from "fixed decoding".
#     Check `vllm serve --help | grep generation-config` on the installed version.
#  2. vLLM rejects a request if prompt_tokens + max_tokens > --max-model-len, so with max_tokens=8000 the
#     prompt must stay under ~8.3k tokens.
set -euo pipefail
PORT="${PORT:-8000}"
# Pragya compute nodes have no internet: point MODEL at the local download dir (see download_model.sh).
MODEL="${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
mkdir -p serve_info
{ date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv; pip freeze | grep -i -E '^(vllm|torch|transformers)=='; echo "model=$MODEL"; } > serve_info/$(hostname)_$(date +%s).txt
exec vllm serve "$MODEL" \
  --served-model-name qwen3-coder-30b-a3b \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --generation-config vllm \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --port "$PORT"
