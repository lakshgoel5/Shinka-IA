# Copilot instructions for COL870_Research

## Project shape

This is a research workspace for automatic heuristic discovery. The root implementation is
the vendored `skydiscover/` Python package, while `problems/` contains the five benchmark
tasks used by this project: `prism`, `cloudcast`, `signal_processing`, `heilbronn_triangle`,
and `circle_packing_rect`.

The root workflow is:

1. `run_skydiscover.py` loads `problems/<name>/config.yaml`.
2. It replaces the config's system prompt with that problem's `prompt.txt`.
3. `skydiscover.optimize.runner.Runner` evolves candidates from
   `initial_program.py` using the configured LLM/search settings.
4. `evaluator.py` scores each candidate. `problems/evalkit.py` runs instances in isolated
   child processes, enforces per-instance time limits, and averages their scores.

Search must use the training split only. Use the validation split after a run to choose a
candidate; validation scores must not affect discovery. Problem-level customization belongs
in `prompt.txt` unless the experiment explicitly changes the shared search implementation.
The `papers/P3_openevolve` and `papers/P8_SkyDiscover` directories are reference submodules,
not the root project's implementation.

## Setup and commands

Use Python 3.10+ and install the root dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The configured LLM endpoint and model are in each problem's `config.yaml` (the checked-in
configs default to a local OpenAI-compatible endpoint at `http://localhost:8000/v1`).

Run discovery for one problem:

```bash
python run_skydiscover.py <problem>
python run_skydiscover.py <problem> --iterations 30 --output outputs/<problem>
```

Evaluate one candidate directly. This is the focused, single-benchmark validation command:

```bash
python problems/<problem>/evaluator.py problems/<problem>/initial_program.py
python problems/<problem>/evaluator.py path/to/candidate.py --split val
```

The evaluator defaults to `train`; use `--split val` only for post-search selection. The
`cloudcast` task needs its external data first:

```bash
bash problems/cloudcast/download_data.sh
```

There is no root test suite, test runner configuration, or lint configuration. For a
lightweight syntax/import check, run:

```bash
python -m compileall skydiscover problems run_skydiscover.py
```

To compile the research report:

```bash
cd report
pdflatex report.tex
```

## Evaluator and experiment conventions

- Each problem keeps its interface in `initial_program.py`, scoring logic in `evaluator.py`,
  data loading in `data.py`, and search settings in `config.yaml`.
- Evaluators should preserve the `evaluate(program_path, split="train")` interface and return
  the shared `EvaluationResult` shape (or the fallback dictionary) through `evalkit.to_result`.
  `combined_score` is the optimization metric; feedback is supplied as an artifact.
- Candidate failures, infeasible outputs, invalid scores, and timeouts score zero. Preserve
  process isolation and cleanup when changing evaluator code.
- `EVAL_PARALLEL` controls evaluator concurrency and defaults to four; keep parallelism within
  available CPU capacity so per-instance timing remains meaningful.
- Keep benchmark data and prompts split correctly: training data drives search, and validation
  data is for later comparison only.
- The root runner injects `prompt.txt` into both the context builder and LLM parameters.
  Avoid duplicating or silently diverging problem prompts in Python or YAML.
- `skydiscover/__init__.py` intentionally lazy-loads heavy optimization imports so the package
  remains cheap to import and standard-library synthesis helpers can run without optional
  dependencies. Preserve this behavior when changing public exports.
