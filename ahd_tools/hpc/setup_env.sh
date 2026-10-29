#!/bin/bash
# Pragya LOGIN NODE: create a Python env with vLLM + our deps. Compute nodes have no internet,
# so everything is installed here, through the campus proxy, into a shared-filesystem location.
# Run in the background so a dropped SSH session does not kill it:
#   mkdir -p ~/ahd/envs ~/ahd/models ~/ahd/logs
#   nohup ~/ahd/setup_env.sh > ~/ahd/logs/setup_env.log 2>&1 &
# Done when the log ends with SETUP_DONE. (Used on 2026-10-19; first run was not yet confirmed finished
# when this file was committed. Check the log and the final import line.)
set -e
export http_proxy=http://proxy22.iitd.ac.in:3128 https_proxy=http://proxy22.iitd.ac.in:3128   # proxy61 also worked; proxy62 did not
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy NO_PROXY=localhost,127.0.0.1
module load anaconda/2025.06
python --version
python -m venv ~/ahd/envs/vllm
source ~/ahd/envs/vllm/bin/activate
pip install -U pip uv
uv pip install vllm "huggingface_hub[cli]" numpy scipy pandas "networkx>=3.2,<3.4" pyyaml tokenizers
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
echo SETUP_DONE
