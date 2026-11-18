GitHub: https://github.com/lakshgoel5/Shinka-IA (branch `main`; method code on branch `instance-aware`)

# IA-Evolve: Instance-Aware Program Evolution

Team:
- Laksh Goel (cs1230848)
- Vijay Balaji (cs5231103)
- Arnav Raj (cs5221652)

IA-Evolve is our change to ShinkaEvolve. Each program keeps its score on every evaluation instance, not just the mean, and the search uses that vector to choose parents, crossover partners and how often to cross over. This repository contains our method, the two baselines we compare against (plain ShinkaEvolve and EvoX), and the five programs we submit for leaderboard 3.

## Folder layout

```
AHD_cs1230848/
  leaderboard3/<task>/cs1230848_heuristic.py   the five submitted programs, one per task
  src/                                         all source code (see "Code map" below)
  extra_problems/                              two extra tasks used only in the report
  selection.json                               which run and rank each submitted program came from
  report.pdf
  readme.md
  problems/                                    NOT included: put the course's problems/ folder here
```

The code looks for `problems/` next to `src/`, inside this folder, or one level above it, so either place works. Every task is a folder `problems/<task>/` with `evaluator.py`, `initial_program.py`, `prompt.txt` and `config.yaml`. The task name used in all commands below is that folder name: `prism`, `cloudcast`, `signal_processing`, `circle_packing_rect` or `heilbronn_triangle`.

## Setup

Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
```

All runs use the same fixed generator, Qwen3-Coder-30B-A3B-Instruct, served by vLLM. It needs one 80 GB GPU; install vLLM there with `pip install vllm`.

```bash
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder-30b-a3b \
    --dtype bfloat16 --max-model-len 16384 --port 8000
```

The search itself runs on CPU and talks to this server over HTTP. If the server is on another machine, pass its address with `--api-base http://<host>:8000/v1`. Without the flag, both runners use `http://localhost:8000/v1`. Sampling settings (temperature 0.99, top-p 0.95, at most 8000 output tokens) are fixed in the configs.

## Score a program

Run from the folder that contains `problems/`:

```bash
python problems/prism/evaluator.py leaderboard3/prism/cs1230848_heuristic.py --split val
```

- `--split` is `train` or `val`. The search only sees `train`. We pick and report programs by `val`.
- The score is `combined_score` in the printed JSON.
- `EVAL_PARALLEL=<n>` sets how many instances are evaluated at once (default 4). Keep it at or below the number of free CPU cores.
- Circle packing and Heilbronn scores can differ slightly between machines.

## Run the methods

All commands are run from `src/`. Each run makes 500 evaluated proposals and writes everything to the `--output` folder.

### IA-Evolve (our method)

```bash
cd src
EVAL_PARALLEL=4 python run_shinka.py prism --instance-aware --output ../outputs/prism_ia
```

- The first argument is the task name.
- `--instance-aware` turns on the whole method: behavioural ties, the complementary crossover partner, the gap-scaled crossover rate, the pre-flight check and the token-accurate prompt budget. The settings are the same for every task. They are saved to `<output>/instance_aware.json`.
- `--output` is the results folder. The default is `src/outputs/shinka/<task>_baseline`, so always set it when running more than one setting.
- `--iterations` is the total number of proposals (default 500, as in all our runs).
- To resume a stopped run, run the exact same command again. It continues from `<output>/programs.sqlite`.

We stopped runs after 5 h (prism, cloudcast, signal_processing) or 10 h (circle_packing_rect, heilbronn_triangle). There is no built-in time limit; stop the process yourself if you want one.

### Ablations

Add `--ablate` to the IA-Evolve command to switch parts off. It takes a comma-separated list:

| part | what is switched off |
|---|---|
| `gate` | the pre-flight check that rejects broken programs before they are evaluated |
| `partner` | choosing the crossover partner that is strong where the parent is weak (a usual archive partner is used instead) |
| `rate` | scaling the crossover rate with the spread of strengths (a fixed rate of 0.25 is used instead) |
| `ties` | treating programs with identical per-instance scores as duplicates when choosing parents |
| `all` | all four above. This is the "base" arm; it still uses the token-accurate prompt budget |

```bash
python run_shinka.py prism --instance-aware --ablate partner --output ../outputs/prism_no_partner
python run_shinka.py prism --instance-aware --ablate partner,rate --output ../outputs/prism_no_partner_rate
python run_shinka.py prism --instance-aware --ablate all --output ../outputs/prism_base
```

### Baseline: plain ShinkaEvolve

The same runner without `--instance-aware`:

```bash
python run_shinka.py prism --output ../outputs/prism_shinka
```

### Baseline: EvoX

```bash
EVAL_PARALLEL=4 python run_skydiscover.py prism --output ../outputs/prism_evox
```

- This runs EvoX through SkyDiscover (vendored in `src/skydiscover/`), using the task's own `problems/<task>/config.yaml`.
- The default `--output` is `outputs/evox/<task>_<date>_<time>` under the current folder.
- To resume a stopped run, add `--checkpoint <output>/checkpoints/checkpoint_<N>` and set `--iterations` to the number of iterations still left. For example, after `checkpoint_250`, pass `--iterations 250`. Checkpoints are written every 10 iterations.

## Results of a run and choosing a program

Both runners write the best program by training score to `<output>/best/best_program.py`. Score it on validation from the folder that contains `problems/`:

```bash
python problems/prism/evaluator.py <output>/best/best_program.py --split val
```

For a ShinkaEvolve or IA-Evolve run that was killed before it wrote `best/`, run `python run_shinka.py <task> --output <output> --export-best-only`. All programs of a ShinkaEvolve or IA-Evolve run are in `<output>/programs.sqlite`.

For the leaderboard we ran IA-Evolve three times per task with the same settings. For each run we re-scored the 10 best programs by training score on the validation split, then submitted the program with the best validation score across the three runs. `selection.json` lists the run, rank, training score and validation score of each submitted program. There were no manual edits.

## Extra tasks

`extra_problems/` contains LLM-SQL and transaction scheduling. We used them only in the report, to test the method on tasks we did not tune on. Copy them into `problems/` to run them:

```bash
cp -r extra_problems/llm_sql extra_problems/txn_scheduling problems/
```

All commands above then work with the task names `llm_sql` and `txn_scheduling`. `evalkit.py` is the shared evaluator helper; copy it as well if `problems/` does not have it.

## Code map

- `src/run_shinka.py`: runs ShinkaEvolve and IA-Evolve (all flags above). Settings shared by all tasks are in `src/shinka_config.yaml`.
- `src/shinka/core/`: our changes to ShinkaEvolve.
  - `sampler.py`: behavioural ties and the complementary partner.
  - `gap_controller.py`: the crossover rate.
  - `preflight.py`: the pre-flight check and repairs.
  - `prompt_budget.py`: the token budget.
  - `async_runner.py`: wires these into the loop.
- `src/shinka_eval.py`: calls `problems/<task>/evaluator.py` for ShinkaEvolve.
- `src/run_skydiscover.py` and `src/skydiscover/`: the EvoX baseline.
- Licences of the two vendored projects: `src/LICENSE-SHINKA`, `src/LICENSE-SKYDISCOVER`.
