#!/bin/bash
# Pragya LOGIN NODE: download Qwen3-Coder-30B-A3B-Instruct (about 61 GB, BF16) through the campus proxy.
# Resumable. Run after setup_env.sh finished:
#   nohup ~/ahd/download_model.sh > ~/ahd/logs/download.log 2>&1 &
#   du -sh ~/ahd/models    # watch progress
# Put the weights on the shared filesystem (/home or /flash), NOT /data (login-node-local).
# Serve with:  MODEL=$HOME/ahd/models/Qwen3-Coder-30B-A3B-Instruct bash ahd_tools/hpc/serve_vllm.sh   (inside a GPU job)
export http_proxy=http://proxy22.iitd.ac.in:3128 https_proxy=http://proxy22.iitd.ac.in:3128
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
source ~/ahd/envs/vllm/bin/activate
(hf download Qwen/Qwen3-Coder-30B-A3B-Instruct --local-dir ~/ahd/models/Qwen3-Coder-30B-A3B-Instruct) \
  || (huggingface-cli download Qwen/Qwen3-Coder-30B-A3B-Instruct --local-dir ~/ahd/models/Qwen3-Coder-30B-A3B-Instruct)
echo DOWNLOAD_DONE
