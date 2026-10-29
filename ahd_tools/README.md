# ahd_tools: harness patches, launcher and offline analysis for SkyDiscover/EvoX

Small, dependency-light tooling around SkyDiscover for the COL870/COL8385 AHD project. Nothing in SkyDiscover is modified: `ahd_patches.py` monkeypatches the controller at start-up and every behaviour is switched by an environment variable, so the same launcher runs the shipped baseline (all switches off) and each intervention (one switch at a time).

**Status.** Everything here was developed and unit-tested locally and exercised with a mock LLM and one weak local model (gemma3:4b). **It has not yet been run against the real Qwen3-Coder-30B-A3B on Pragya.** Treat local results as evidence about the *validity layer* (does a response become a valid candidate?), not about search quality.

## Files

| File | What it does |
|---|---|
| `ahd_diff.py` | Pure-python SEARCH/REPLACE application: exact (= shipped behaviour), tolerant (trailing whitespace, indentation shift, optional fuzzy single-block match), atomic mode, a fenced-rewrite fallback spliced into the `EVOLVE-BLOCK` only, and pre-evaluation screens (syntax error, no-op, docstring-only edit, empty stub) |
| `test_ahd_diff.py` | Unit tests for the above (`python ahd_tools/test_ahd_diff.py`) |
| `ahd_patches.py` | Monkeypatch layer: logs every LLM call, parse outcome and evaluation to `events.jsonl`, stores raw (parent, response) pairs in `replay.jsonl`, optional token-budgeted prompts, tolerant diffs, rewrite fallback, screens, and an evaluation-count budget |
| `run_ahd.py` | Installs the patches, then runs the normal `skydiscover optimize` CLI in-process |
| `run_task.py` | One `(task, search, seed)` run under the protocol: seed, 500-iteration cap, per-task wall-clock limit (5 h / 10 h), config + manifest written next to the logs |
| `replay_diffs.py` | Offline, exactly paired replay of logged raw responses through alternative matchers; children are scored by the real task evaluator |
| `select_on_val.py` | Scores logged programs of a finished run on the validation split and writes the chosen program (`<kerberos>_heuristic.py`) |
| `prompt_stats.py` | Real token counts of logged prompts with the Qwen tokenizer (Qwen2.5 tokenizer from the local HF cache; Qwen3-Coder shares the vocabulary) |
| `mock_llm.py` | Fake OpenAI-compatible server for plumbing tests (canned diffs, prose, syntax errors, crashes; `--mode anchor` always returns a valid unique edit) |
| `strategies/valid_elite.py` | Static EvoX-seed replacement: parents and context only from valid programs, rank-weighted, discounted by number of children |
| `hpc/` | Scripts for Pragya (PBS): environment setup, model download, a GPU probe job, a vLLM serve script, seed runner |
| `results/` | Raw logs and the replay table of the gemma3:4b / prism experiment (2026-10-19) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy scipy pandas networkx pyyaml
pip install tokenizers                     # for token counting
pip install -e papers/P8_SkyDiscover      # or the checkout from the `skydiscover` branch
git submodule update --init --recursive   # if the submodule is empty
```

The tools find the task folder (`problems/`) and the SkyDiscover checkout automatically (`ROOT/problems`, then `ROOT/starter_kit/col8385_project/problems`; `ROOT/skydiscover`, `ROOT/papers/P8_SkyDiscover`, `ROOT/vendor/skydiscover`).

## Environment switches (`ahd_patches.py`)

| Variable | Meaning |
|---|---|
| `AHD_LOG_DIR` | where `events.jsonl` / `replay.jsonl` go (set automatically by `run_task.py`) |
| `AHD_DIFF_MODE` | `shipped` (default, untouched), `exact`, `tolerant`, `tolerant_atomic` |
| `AHD_FUZZY` | `1` enables fuzzy single-block matching in tolerant modes |
| `AHD_REWRITE_FALLBACK` | `1`: if no usable diff, splice a fenced full rewrite into the parent's `EVOLVE-BLOCK` (must keep the same top-level definitions) |
| `AHD_SCREEN` | `1`: reject syntax errors, no-ops, docstring-only edits and empty stubs before they cost an evaluation |
| `AHD_TOKEN_BUDGET` | e.g. `8250`: drop context programs until the prompt fits (0 = off) |
| `AHD_MAX_EVALS` | stop after N real evaluations (0 = off) |
| `AHD_NUM_CTX` | context-program count for `strategies/valid_elite.py` |

## Typical commands

```bash
# baseline as shipped, then with all validity interventions on (swap --api-base / model for your endpoint)
python ahd_tools/run_task.py --task prism --seed 0 --tag shipped
python ahd_tools/run_task.py --task prism --seed 0 --tag ahd \
  --env AHD_DIFF_MODE=tolerant --env AHD_REWRITE_FALLBACK=1 --env AHD_SCREEN=1 --env AHD_TOKEN_BUDGET=8250

# EvoX with strategy evolution switched off, valid-only elitist strategy
python ahd_tools/run_task.py --task prism --seed 0 --tag valid_elite \
  --set search.switch_interval=100000 --set "search.database.database_file_path=$PWD/ahd_tools/strategies/valid_elite.py"

# paired offline replay of logged responses, then pick the submission on validation
python ahd_tools/replay_diffs.py --replay runs/prism/evox-ahd/seed0/ahd_logs/replay.jsonl --problem problems/prism
python ahd_tools/select_on_val.py --run runs/prism/evox-ahd/seed0/output --problem problems/prism --out <kerberos>_heuristic.py
```

`--set a.b.c=value` overrides a config key and `--env KEY=val` sets a harness switch; both are recorded in `manifest.json`.

## What the local experiment showed (validity layer only)

gemma3:4b under the shipped harness produced a SEARCH/REPLACE block in 0 of 15 attempts (it returns full fenced rewrites), so no evaluation was spent. Replaying all 20 raw responses on prism: a rewrite fallback makes all 20 usable; the screen (10 docstring/comment-only edits, 9 empty stubs) leaves exactly one candidate to evaluate, which is the only one that improved the program (21.749 to 21.886 on train). n = 20, one weak non-coder model, one task: see `research/NOTES.md` for caveats.
