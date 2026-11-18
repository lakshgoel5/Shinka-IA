GitHub: https://github.com/lakshgoel5/COL870_Research  (branch `submission-ahd`; method code on branch `instance-aware`)

# IA-Evolve: Instance-Aware Program Evolution (COL870 leaderboard 3)

Team (kerberos): Laksh Goel (cs1230848, submitting member), Vijay Balaji (cs5231103), Arnav Raj (cs5221652).

## What is in this folder

```
AHD_cs1230848/
  leaderboard3/<task>/cs1230848_heuristic.py   the five programs to evaluate (one per task)
  src/                                         all source code (ShinkaEvolve + our method)
  problems/                                    NOT included: place the shared problems folder here
  report.pdf
  readme.md
```

The five heuristics come from three runs (seeds) of the same method configuration on every task, with no manual edits. For each task we took the program with the best validation score among the top 10 programs by training score of each of the three runs (`selection.json` lists the seed, rank, training and validation score of each submitted program, and the best validation score of every seed).

## Environment

Python 3.11. The generator is Qwen3-Coder-30B-A3B-Instruct (BF16, context 16,384, temperature 0.99, top-p 0.95, max output tokens 8000) served with vLLM under the name `qwen3-coder-30b-a3b`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r src/requirements.txt            # search code and evaluators
pip install vllm                                # only needed to serve the model (GPU machine)
```

## Check a submitted program

Run from the folder that contains `problems/` (the evaluators live there):

```bash
python problems/prism/evaluator.py leaderboard3/prism/cs1230848_heuristic.py --split val
```

Tasks: `prism`, `cloudcast`, `signal_processing`, `circle_packing_rect`, `heilbronn_triangle`. Circle and Heilbronn scores can differ slightly between machines.

## Rerun the method

1. Serve the model (80 GB GPU) on port 8000:

```bash
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder-30b-a3b \
    --dtype bfloat16 --max-model-len 16384 --port 8000
```

2. Run the full method on a task (500 evaluations; `EVAL_PARALLEL` is the number of parallel evaluations):

```bash
cd src
EVAL_PARALLEL=4 python run_shinka.py prism --instance-aware --output ../outputs/prism_ia_full \
    --api-base http://localhost:8000/v1
```

Time limits used in our runs: 5 h for prism, cloudcast, signal_processing; 10 h for circle_packing_rect, heilbronn_triangle. A stopped run resumes by re-running the same command.

3. Pick the program to submit: re-score the top 10 programs of `outputs/<run>/programs.sqlite` (by training score) on the validation split with the command above, and keep the best.

Ablations (same command plus `--ablate gate,partner,rate,ties` or `--ablate all` for the base arm). Cluster job files are in `src/jobs/` (PBS, `run_shinka_shared.pbs`, `serve_shared_vllm.pbs`).

`src/run_shinka.py` finds `problems/` next to it, one level up (inside this folder) or two levels up (beside this folder), so it works both in the repository and in this folder layout.

## Code map

- `src/run_shinka.py`: entry point; `--instance-aware` switches on all parts of the method.
- `src/shinka/core/`: `sampler.py` (behavioural ties, complementary partner), `gap_controller.py` (crossover rate), `preflight.py` (static check and repairs), `prompt_budget.py` (token budget), `async_runner.py`.
- `src/shinka_eval.py`: bridge to `problems/<task>/evaluator.py`.
- `src/extra_problems/`: two extra tasks (LLM-SQL, transaction scheduling) used in the paper only; copy them into `problems/` to run them.
