# Pragya HPC: what we found (2026-10-20)

Practical notes from getting onto Pragya. Nothing here contains credentials. Replace `<kerberos>` with your own ID.

## Which cluster

- **Pragya = `pragya.iitd.ac.in`.** `hpc.iitd.ac.in` is the *older* IITD cluster. Our course credits live on Pragya; the old cluster's course projects are expired ("Project has already ended").
- Both names only resolve on the **IITD network or VPN** (no public DNS record). Off campus, connect the VPN first.
- First login shows a host-key prompt. The ED25519 fingerprint we saw for `pragya.iitd.ac.in` was `SHA256:zAR6A+I0bNKey7Co2xgFT+BOg6Nvt/KinhLiddsL8Ck`; compare before typing `yes`.
- Never run experiments on the login node (the old guide says it can get your access terminated).

## Scheduler and queues

- **PBS Pro 2026.0.0** (`qsub`, `qstat`, `qdel`, `pbsnodes`); there is no SLURM (`sbatch` does not exist).
- Credits: `amgr login`, then `amgr ls project` and `amgr checkbalance project -n <project>`. Our project is named like `col870.<kerberos>.course`. The unit of the balance is not yet measured (the `debug` queue costs nothing, `standard` has cost factor 1, `high` 2.5).
- Queues: `debug` (30 min max, cost 0), `standard` (96 h max, min 1 GPU, 10 running jobs per user), `high` (priority, cost factor 2.5). Submit with `-P <project> -q <queue>`.
- GPU nodes: 49 nodes list 8 GPUs each (plus a few with 1 to 7). The one node we probed (`amilan001`) has **NVIDIA A100-SXM4-80GB** GPUs, 1 TB RAM, driver 580.105.08. BF16 is supported; the 61 GB weights fit on one GPU with about 10 GB left for the KV cache (about 5 concurrent 16k-token requests).
- A free 5-minute probe: `qsub -P <project> ahd_tools/hpc/gpu_probe.pbs`.

## Internet and storage

- **Compute nodes have no internet.** The **login node** reaches the internet only through the campus proxies: `proxy22.iitd.ac.in:3128` and `proxy61.iitd.ac.in:3128` worked (HTTP 200 for pypi.org and huggingface.co, no password needed); `proxy62` did not. So installs and downloads happen on the login node.
- `/home` and `/flash` are shared Lustre (11 PB, no per-user quota shown). `/scratch` exists but is root-owned. `/data` is the login node's local disk, so compute nodes cannot see it.
- Modules of interest: `cuda/12.6`, `cuda/13.0`, `nccl`, `Apptainer`, `anaconda/2025.06`, `conda-2025/pytorch-gpu-2.9.1`. No `vllm` module, so we install it into our own venv.

## Setup steps (scripts in `ahd_tools/hpc/`)

1. `setup_env.sh` on the login node (background; installs vLLM and our dependencies through the proxy).
2. `download_model.sh` on the login node (about 61 GB, resumable).
3. In a GPU job, start `serve_vllm.sh` with `MODEL` set to the local weights directory. It passes `--generation-config vllm` so the model repository's sampling defaults are not silently applied.
4. Run `run_task.py` pointed at that server (`--api-base`), starting with a short pilot in the free `debug` queue.

## Open points

- Whether vLLM returns HTTP 400 when prompt tokens plus `max_tokens` exceed 16,384 (verify with one deliberately long request).
- Real seconds per call and tokens per call on the A100 (needed to plan seeds and ablations).
- The credit unit, from a before/after balance around one short `standard` job.
- Which project/queue the TA wants us to charge.
