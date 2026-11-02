# Handoff: agent on Pragya (folder `~/ahd`)

Written 2026-11-02. Read this file fully before you do anything.

## 1. The project in four lines
- Course COL8385/COL870 "Automated Heuristic Discovery". We build an LLM-guided evolutionary search that must beat EvoX on 5 tasks:
  `prism`, `cloudcast`, `signal_processing`, `heilbronn_triangle`, `circle_packing_rect`.
- The model is fixed: Qwen3-Coder-30B-A3B-Instruct (temperature 0.99, top-p 0.95, max 8000 tokens, context 16,384).
- Limit: at most 500 evaluations per task. Wall clock: 5 h (prism, cloudcast, signal) or 10 h (the two math tasks).
- The same search code must run on all tasks. Only the prompt text may differ per task.

## 2. Where things are (user `cs5231103`, home `/home/cse/dual/cs5231103`)
| What | Path |
|---|---|
| Repo | `~/ahd/COL870_Research` (branch `vijay/ahd-flags`, may be behind GitHub) |
| Python env for searches | `~/ahd/envs/skyd` (use `~/ahd/envs/skyd/bin/python`) |
| vLLM env, model | `~/ahd/envs/*/bin/vllm`, `~/ahd/models/` |
| Run outputs | `~/ahd/COL870_Research/outputs/<task>_<arm>_<tag>/` |
| Logs | `~/ahd/logs/run_*.log`, `select_*.log`, `vllm_<jobid>.log` |
| My job files | `~/ahd/COL870_Research/jobs/vijay/` (`gpu_job.pbs`, `submit_all.sh`, `common.sh`, `setup_env.sh`) |
| Notes | `notes/CHANGES_AND_RESULTS.txt`, `notes/RESULTS_AND_SHINKA.txt` |

Do NOT edit or run the files in `jobs/*.pbs` (without `vijay/`). Those belong to a teammate (Laksh) and use his paths.

## 3. The cluster (Pragya, PBS Pro)
- Project code: `col870.cs5231103.course`. Use queue `standard_ext` (max 96 h, 10 running jobs per user, 20 queued).
  `standard`, `high` (costs 2.5x), `debug` also exist. Do not use `high` without asking.
- Compute nodes have NO internet. The login node reaches the web only through the campus proxy
  (`http_proxy=http://proxy62.iitd.ac.in:3128`). Set `HTTP_PROXY`/`HTTPS_PROXY` to the same value if a tool needs it.
- A job (`gpu_job.pbs`) starts its own vLLM on one A100-80GB and runs several searches against it at once.
- Useful: `qstat -u $USER`, `qstat -f <jobid>`, `tail -f ~/ahd/logs/run_<task>_<arm>_<tag>.log`.

## 4. What exists (the harness)
- `run_skydiscover.py <task> --arm <arm> --iterations 500 --output <dir>`. Arms:
  `stock` (nothing installed), `safe`, `valid`, `valid_nometa`, `valid_stag`.
- `ahd/ahd_patches.py` holds the harness changes (screens, token budget, valid-only parents, logging). `ahd/ahd_diff.py` has the matcher and screens.
- `ahd/select_on_val.py --run <run dir> --problem problems/<task> --top-k 20 --out <run>/val_selected.py`
  scores the best train programs on the validation split. The job runs it at the end.
- `ahd/audit_hacks.py` checks for evaluator exploits (see section 6).
- `ahd/lab/` is a separate ask/tell lab for cheap experiments with Haiku subagents (runs in a cloud session, not here).

## 5. State on 2026-11-02
- 10 jobs were submitted on `standard_ext`: circle_s0/s1, heil_s0/s1, signal_s0/s1, prism_s0/s1, cloud_p2, cloud_p3.
  Last seen: circle and heil jobs and cloud_p3 still running; the others finished and wrote `val_selection.json`.
- Results so far (best train, 2 seeds): prism 25.4 to 26.15, signal 0.62 to 0.67, Heilbronn 0.23 to 0.84,
  circle 0.90 to 0.9993, cloudcast at the seed score 0.00526 (one run 0.00613).
- Validation of the selected programs: prism 25.1 to 25.7, signal 0.569 to 0.669, cloudcast 0.0095 to 0.0102.
- Teammate baselines (EvoX, val): prism 21.82, signal 0.660, circle 0.886, Heilbronn 0.605, cloudcast 0.0095 (= seed).

## 6. Evaluator exploits (important)
The course evaluators do not enforce two rules. Staff said they will not fix them and want such cases named in the report.
- signal_processing: the filter must be causal, but this is not checked. A filter that reads future samples scores higher.
- cloudcast: the validator does not compare the edge costs a program returns with the real graph. A program can set cheaper costs.
Run the audit on every program we may submit:
```
cd ~/ahd/COL870_Research
~/ahd/envs/skyd/bin/python ahd/audit_hacks.py signal    --glob 'outputs/signal_processing_*/val_selected.py'
~/ahd/envs/skyd/bin/python ahd/audit_hacks.py cloudcast --glob 'outputs/cloudcast_*/val_selected.py'
```
A line that starts with `FLAG` means the score is not trustworthy. (If `ahd/audit_hacks.py` is missing, the repo copy is old: it is in commit 2529f3b.)

## 7. Your first tasks, in order
1. Get the repo up to date. `git pull` has failed on Pragya before (the remote is SSH and there is no internet). Try HTTPS through the proxy:
   `git -c http.proxy=$http_proxy pull https://github.com/lakshgoel5/COL870_Research.git vijay/ahd-flags`.
   If that fails, tell me; I can copy files from my Mac with rsync. Do not force anything.
2. Run `qstat -u $USER` and list which of the 10 jobs are done.
3. For every finished run, check that `val_selection.json` exists. If missing, read `~/ahd/logs/select_*.log` and report the error.
4. Run the audit commands in section 6 and report the output as a table (run, FLAG or clean, message).
5. Report. Do not submit new jobs.

## 8. Rules (hard)
- Never ask for, read, store or type credentials, tokens or passwords. I enter my own Kerberos password and GitHub token.
- Do not delete anything in `outputs/`, `logs/`, `models/`, `envs/`.
- Do not `qdel` any job unless I name it. Do not submit jobs unless I say so. Keep to 10 running jobs.
- Do not push to GitHub. Do not edit prompts under `problems/*/prompt.txt` unless I ask.
- Run long commands in the background or as jobs. The login node is shared: no GPU work, no heavy CPU runs there.
- Report numbers as they are, including failures. Say what you did not check.

## 9. Open questions (TA, not yours to decide)
- Do failed attempts count in the 500 evaluations? Are algorithm hints in `prompt.txt` allowed? Is patching the harness allowed?
- Prism, signal and circle prompts contain "HOW TO SEARCH" hints written by a teammate. Cloudcast has none.
