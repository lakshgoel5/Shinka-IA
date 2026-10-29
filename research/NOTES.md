# COL8385 AHD project: working notes (updated 2026-10-19)

> **Layout note.** Written in a local checkout where the starter kit lived in `starter_kit/col8385_project/` and a SkyDiscover clone in `vendor/skydiscover/`. In this repo the same files are `problems/` and `papers/P8_SkyDiscover` (or the `skydiscover` branch); `ahd_tools/` finds either layout. Local run directories (`runs/`, `.venv/`) are not committed.

## Layout
- `COL8385_Project.pdf`: the assignment. Deadlines: LB1 31 Oct, LB2 10 Nov, final 17 Nov 2026.
- `starter_kit/col8385_project/`: unzipped kit (problems, evaluators, configs). **Not modified.**
- `vendor/skydiscover/`: shallow clone of github.com/skydiscover-ai/skydiscover (rev 0d932b6), installed editable in `.venv`.
- `.venv/`: Python 3.13.9, numpy/scipy/pandas/networkx 3.3 + skydiscover 0.2.0.
- `ahd_tools/`: my tooling
  - `mock_llm.py`: fake OpenAI server for plumbing tests only (no scientific value).
  - `run_task.py`: one (task, search, seed) run under the protocol + manifest + wall-clock cap.
  - `select_on_val.py`: scores logged programs on the validation split, picks the submission.
  - `hpc/serve_vllm.sh`, `hpc/run_seeds.sh`: for the cluster. **Untested** (no GPU here).

## Baselines of the provided initial programs (local, deterministic)
| task | train | val | note |
|---|---|---|---|
| prism | 21.749 | 21.188 | score = mean 1/maxKVPR; whole 50-instance train split evaluates in 0.3 s |
| cloudcast | 0.00526 | 0.00951 | score = 1/(1+cost); 3 s per split |
| signal_processing | 0.5112 | 0.5078 | no-filter identity scores 0.463 |
| heilbronn_triangle | 0 | (same) | initial program returns zeros, so b = 0 |
| circle_packing_rect | 0 | (same) | initial program returns zeros, so b = 0 |

## Reference points I wrote by hand (NOT for submission; only to gauge headroom)
- circle_packing_rect: 50 s multi-start SLSQP -> **0.9976** (1.0 = AlphaEvolve's 2.3658).
- heilbronn_triangle: 50 s multi-start SLSQP -> **0.8348**.
- prism: binary-search + best-fit-decreasing -> 19.85 (worse than initial 21.75).
- signal_processing: Holt causal filter -> 0.511 (no gain over initial).

## Findings about the SkyDiscover/EvoX baseline (from reading the code + a mock-LLM run)
1. **EvoX loop is sequential.** `CoEvolutionController.run_discovery` awaits one `_run_iteration` at a time;
   `max_parallel_iterations` exists in the base controller but EvoX does not use it. Wall-clock = 500 x (LLM latency + eval).
2. **Evaluation is nearly free** (0.3-3 s per split) so wall-clock is dominated by LLM generation, except where
   candidate programs themselves run optimisers (math tasks, up to 360 s per eval).
3. **Failed LLM attempts consume the iteration budget.** `iteration += attempts_used` (3 retries per iteration), so a
   parse/diff failure costs up to 3 "iterations" although nothing was evaluated. Ask the TA how "500 evaluations" is counted.
4. **`apply_diff` needs exact whole-line matches including indentation** (`code_utils.py`). A weak model that drops
   or changes whitespace in a SEARCH block gets "none matched" and wastes the attempt. A tolerant matcher is a cheap,
   task-independent fix, and an easy ablation.
5. **Stagnation threshold is an absolute 0.01** (`DEFAULT_IMPROVEMENT_THRESHOLD`) in raw score units, and the switch
   window is 10% of iterations (=50 of 500). Score scales differ by task (prism ~22-30, cloudcast ~0.005, signal ~0.5,
   math ~0-1), so "stagnation" means different things per task, and on cloudcast almost no improvement can exceed 0.01.
6. **The meta-step asks the 30B model to write a whole `EvolvedProgramDatabase` Python class**; the paper used GPT-5.
   The real failure rate is unknown: my mock broke strategies on purpose, so it only shows the fallback path runs.
   Measure it on the real model in the pilot.
7. Seeds: `search.database.random_seed` seeds the DB RNG only; LLM sampling is not seeded by the client.
8. Prompt size in the mock run reached ~18k chars (~5k tokens) on the tiny prism program; real prompts grow with the
   evolved program + 4 context programs. 16384 context - 8000 max_tokens leaves ~8.3k prompt tokens.

## Stage 0/1 results (2026-10-19/20; local, weak model = gemma3:4b via ollama, so validity-layer evidence only)
Tooling added in `ahd_tools/`: `ahd_diff.py` (tolerant matcher, rewrite splice, screens; `test_ahd_diff.py`, all pass),
`ahd_patches.py` + `run_ahd.py` (monkeypatch layer, env switches `AHD_*`, event log, eval-count budget),
`replay_diffs.py` (offline paired replay of logged raw responses), `prompt_stats.py` (real Qwen-tokenizer counts),
`strategies/valid_elite.py` (R6 static strategy; run with `--set search.switch_interval=100000 --set search.database.database_file_path=...`).

1. **Real token counts (Qwen tokenizer, seed-size programs, parent + 4 contexts):** prism 5.1k, cloudcast 6.5k,
   signal_processing **9.4k (> 8,384 budget)**, heilbronn 1.9k, circle 2.3k. Python is ~4.4 chars/token, so the research
   notes' 3.0-3.5 chars/token estimates (11-13k for signal) were too pessimistic; the overflow itself is real.
   Cloudcast has only ~1.9k tokens of headroom (+1.1k per extra context program) so it overflows once programs grow.
2. **gemma3:4b under the shipped harness: 15 of 15 attempts produced no SEARCH/REPLACE block** (all `no_blocks`), so zero
   evaluations were spent and the search made no progress. The model returns a full fenced rewrite instead of a diff,
   despite an explicit format instruction in the prompt. Whitespace-tolerant matching recovers nothing (the problem is
   format absence, not whitespace). The live arm with all interventions on (tolerant + rewrite fallback + screen) also
   reached **0 evaluations in 5 attempts**: its screen rejected 4 comment-only rewrites and 1 stub. So the interventions
   stop wasted evaluations but cannot create an improvement the model cannot produce.
3. **Replay of all 20 raw responses** (both live runs; all parents = the seed; children scored by the real prism evaluator,
   train): shipped = 0 candidates; + rewrite fallback (splice fenced code into the parent's EVOLVE-BLOCK, require the same
   top-level defs) = 20 evaluations, 11 valid, 1 better than parent; + screen (docstring-only no-op and stub-function
   checks) = **1 evaluation, and it is the only improving one (+0.137, 21.749 -> 21.886)**. 10/20 children were
   docstring/comment-only edits, 9/20 empty stubs. The shipped prompt itself asks for "a concise docstring at the start of
   functions" and to "consider simplifying", which likely feeds the docstring-only edits; it also states a generic 360 s
   time limit although prism's real limit is 10 s per instance.
   Caveat: n=20, one weak non-coder model, one task; a Qwen3-Coder-30B run may look very different. Raw logs and the
   replay table are in `ahd_tools/results/gemma3_4b_prism_2026-10-19/`.
4. Per-instance feedback is only shown for the parent: 816 tokens (17% of the prism prompt), ~100 tokens on cloudcast and
   signal_processing. Not a major lever. Speed of gemma3:4b on this Mac: ~15 tok/s decode, ~150 tok/s prefill, so ~1 min per
   attempt; too slow for multi-arm comparisons, which have to run on the HPC with the real model.

## Open questions for the TA
- How are "500 evaluations" counted (failed generations, retries)?
- Must meta/reflection LLM calls also use Qwen (not GPT-5 like the EvoX paper)? Assumed yes.
- Can concurrent runs share one vLLM server within the wall-clock accounting?
- Which vLLM sampling defaults are allowed (generation_config.json top_k / repetition_penalty)?
