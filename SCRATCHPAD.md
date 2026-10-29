# Scratchpad for project

## Submodules
- Update submodules: `git submodule update --init --recursive`

## Report
- Official Neurips template picked
- Compile report: `pdflatex report.tex`

## Resources
Start with ShinkaEvolve, then Evox, then finally SkyDiscover

### Openevolve
- [HuggingFace blog on Openevolve](https://huggingface.co/blog/codelion/openevolve)

Two phase approach:
1. Initial exploration:
focus on different fundamental approaches

2. Breaking plateau
focus on radical innovations
increase islands, population size, Updated system prompt to suggest optimization techniques
reduce exploitation ratio

Crucial factor of OpenEvolve success:
- Low latency is essential - We need many generations, so fast inference is crucial
- Model diversity helps - Different models have different strengths
- Best combination: Gemini-Flash-2.0-lite + Gemini-Flash-2.0 for most tasks
- Cerebras AI's API provided the fastest inference speeds
- For circle packing: Gemini-Flash-2.0 + Claude-Sonnet-3.7 worked best
Using a faster model for most generations with occasional calls to a more powerful model provides the best results.

---
### FunSearch
Ingredients:
- Best shot prompting
- Program in the form of a skeleton, evolving only critical program logic
- Island based evolutionary method
- scale it asynchronously

How it is different from other methods. It produces programs generating solution, rather than producing solutions directly.

The input to FunSearch is a specification of the problem in the form of an 
- evaluate function, 
- an initial implementation of the function to evolve, which can be trivial, and potentially a skeleton.

Islands:
- To encourage diversity, they adopt an islands model, also known as a multiple population and multiple-deme model.
- To sample from the program database, we first sample an island and then sample a program within that island, favouring higher-scoring and shorter programs
- Crucially, we let information flow between the islands by periodically discarding the programs in the worst half of the islands
- In practice, we set k = 2, as two functions lead to better results compared to just one, with diminishing returns beyond that.

---
### AlphaEvolve

In each round, a prompt sampler selects a parent program along with other useful prior programs or ideas. An LLM proposes a code diff. The system applies the diff, evaluates the candidate, and stores the program and its results for future sampling. 

The authors used Gemini 2.0 Flash and Pro as an ensemble. Flash handled high-throughput candidate generation, and Pro supplied occasional stronger suggestions.

FunSearch evolved a single Python function. AlphaEvolve instead evolves larger programs spanning multiple components. It evolves whole code files, uses frontier LLMs and richer context, and supports multiple evaluation metrics.

---
### GEPA: Prompt evolution
[Youtube video on GEPA](https://www.youtube.com/watch?v=4sX_He5c4sI)

Run -> Reflect -> Keep pareto pool

1. Run:
Run on few examples and collect feedback

2. Reflect:
An LLM reeads the feedback and generates a new prompt

3. Keep pareto pool:
keep prompts that even win on one example

Loop keeps only best, and gets stuck in local optima

GEPA can optimize anything that can be expressed as piece of text, and can be scored. Eg. Python

---
### ShinkaEvolve
[Blog post on ShinkaEvolve](https://sakana.ai/shinka-evolve/)
[Youtube](https://youtu.be/EInEmGaMRLc?si=zo4lwRg_nVPFVo8D)


## Constraints
Model:
- BF16
- temperature 0.99
- top-p 0.95
- max output tokens 8000

Program:
- initial program given
- Prompt must not include program code written outside the run, it can use programs written within the run
- Code and configuration must remain same across tasks, only prompt can change

Free to design prompt and context(prompt.system message)
Each task can have different prompt

Time:
- 5hr for prism, cloudcast, signal processing
- 10hr for triangle and circle
- 500 evaluation budget

Additional LLM calls for reflection, critique, multi-agent approaches, or other purposes are allowed and do not count toward the evaluation budget.

Setup:
- log the programs generated throughout each run, including their evaluation scores on train sets and relevant metadata
- Use this log to score the logged programs on the validation set and select the one you submit

Data:
- The training set must be used exclusively for heuristic discovery and fitness evaluation during search,
- while the validation set should be used to select the best heuristic for submission

# Thoughts
Invent a better **search procedure** that helps a fixed LLM discover heuristics under the same 500-evaluation budget

- First reproduce a minimal EvoX-like baseline, with our LLM and LLM settings, and run a pilot of 30–50 evaluations on heilbronn_triangle
- Log: valid-candidate rate, score improvement per evaluation, operator, parent, failure category, train score, validation score, tokens, and elapsed time. The assignment explicitly expects logging, pilot-based compute estimation, checkpointing, and reporting wall-clock time, token usage, and valid-candidate rate.
- Assignment says: log the programs generated throughout each run, including their evaluation scores on train sets and relevant metadata

# Motivation:
Evox periodically rewrites the whole search strategy (parent selection, operator choice, inspiration selection) using an LLM when progress stagnates, over three operators (local refinement, structural variation, free-form). We ask whether a lightweight, statistical controller can adapt the *operator choice* online more cheaply and robustly with a weak generator, using per-candidate, validity-aware rewards instead of LLM-written strategies.

With a fixed 30B generator and only 500 evaluations, I think EvoX’s weak point is the meta-loop. If the same weak model writes the strategies, a broken or degenerate strategy wastes an entire window. A related paper(https://arxiv.org/pdf/2609.40340) from Sept 2026, found that Qwen3.5-9B did not benefit from an added co-evolution loop because it often failed to apply what it retrieved. That’s a different method, so treat it as a hint rather than evidence.

# What Evox does:
EvoX defines three prompt-level edit operators:

| EvoX operator       | Meaning                                         | Role                           |
|---------------------|-------------------------------------------------|--------------------------------|
| Local refinement     | Small, localized change to code or parameters   | Exploitation                   |
| Structural variation | Redesign the program’s algorithm or overall structure | Exploration                   |
| Free-form variation  | LLM may make any scope of change                | Flexible/default exploration    |

At each candidate-generation step, the active search strategy chooses a parent program, optionally selects “inspiration” programs, and chooses one of these three operator instructions for the LLM prompt.

## Hypotheses so far to test (falsifiable)
- H1: With the 30B generator, a non-trivial fraction of LLM-written strategies crash or are degenerate (e.g. one operator forever, no inspirations, no-op), wasting evaluation windows.
- H2: A dry-run guard with fallback reduces wasted windows and improves sample efficiency.
- H3: A bandit over the three operators, with no meta LLM calls, is competitive with EvoX at lower compute.
- H4: The stagnation window matters; a fixed window is wasteful when the valid rate is low.

## Evidence for H1 (from the 50-iter heilbronn pilot, already local — no cluster needed)

Decoded `outputs/evox/heilbronn_triangle_pilot/search/iteration_{1..7}/metadata.json`: each is one meta-evolution
event (new LLM-written `EvolvedProgramDatabase` deployed, scored by `LogWindowScorer` over a `search_horizon`-iteration window).

| # | window (solution iters) | real score start→end | window `combined_score` | outcome |
|---|---|---|---|---|
| 1 | 6–11  | 0.00697 → 0.00697 | 0.0    | dead |
| 2 | 11–17 | 0.00697 → 0.00697 | 0.0    | dead |
| 3 | 17–32 | 0.00697 → 0.2744  | 0.120  | big win (new best) |
| 4 | 32–37 | 0.2744 → 0.2777   | 0.0018 | negligible |
| 5 | 37–42 | 0.2777 → 0.2777   | 0.0    | dead |
| 6 | 42–47 | 0.2777 → 0.2851   | 0.0041 | small |
| 7 | 47–52 (cut at 49) | 0.2851 → 0.4562 | 0.096 | win |

**3/7 (43%) of deployed strategies produced zero improvement for their entire window**, despite all 7 passing
EvoX's structural dry-run (`validity: 1` from `search_strategy_evaluator.py` — API shape / metric-preservation /
sampling-contract checks only, no behavioral check). Diffed dead strategy #1 against winning strategy #3's
generated code: both are well-formed, plausible self-tracking logic (stagnation counters, parent/label usage
counts). Structurally and stylistically indistinguishable — only spending the window reveals which is useless.

Sharpened H1: EvoX's dry-run is free but purely structural. There is no behavioral pre-check, so a
plausible-but-degenerate strategy silently burns a full `switch_interval`-iteration window (10% of the whole
budget in the 500-eval real runs) before being replaced. This is the concrete, falsified-by-data motivation for
a cheap pre-deployment behavioral signal (H2) and/or a non-LLM controller that never risks a whole window on
one untested idea (H3).

Built `analysis/parse_evox_log.py` (works at any log level — reads `logs/evox_*.log` for per-iteration
timing, highest `checkpoints/checkpoint_*/programs/*.json` for score+validity, `search/iteration_*/metadata.json`
for the window table; produces the table above automatically plus CSVs). Run:
`python3 analysis/parse_evox_log.py outputs/evox/<run> --csv-prefix outputs/evox/<run>/analysis`.

Re-running it on the pilot surfaced one more number: **valid-candidate rate 95.9%** (47/49 logged solution
iterations had no error / n_failed==0). So the 30B generator itself is fine — the waste is specifically in
meta-strategy quality (43% dead windows), not in base candidate generation. This sharpens the contribution
further: don't bother guarding candidate generation; guard/replace the *meta-strategy* step.

TODO once the five 500-eval jobs land: run this script on each `outputs/evox/<task>/` to check whether the
43%-dead-window rate holds at the larger horizon (switch_interval=50 instead of 5) and whether valid-rate stays
~95%+ across all five tasks.

## circle_packing_rect: early timeout risk (job 142721, 2026-10-29 17:18 IST)

First 11 solution iterations, 2 hit the evaluator's hard timeout exactly (`TIME_LIMIT=360s + GRACE=10s = 370s`,
iterations 4 and 6 — LLM-written `scipy.optimize.minimize` with many restarts over 21 circles). `Checkpoint 10:
best=combined_score=0.0000` is expected this early (`b_t=0` for this task; heilbronn pilot also stayed at 0
until iteration ~17).

Pace check: 11 iters in ~20.5 min. Including the 2 timeouts, avg ~114s/iter -> projected ~15.8h for 500 evals,
over the 10h cap. Excluding them, avg ~51s/iter -> projected ~7.1h, comfortably inside budget. So 2/11 (18%)
timeout rate is the swing factor: watch the next 20-30 iterations. If timeouts stay this frequent, the job will
be walltime-killed before reaching 500 evals (report as effective-budget loss from slow scipy candidates, not
as a bug) — nothing to fix mid-run, restarting would lose progress.

## Full-run health check (2026-10-29 ~19:30 IST, after terminating 4/5 jobs)

User terminated prism/circle_packing_rect/cloudcast/heilbronn_triangle (signal_processing left running —
it had logged "New best solution found"). Ran `analysis/parse_evox_log.py` on each `outputs/evox/<task>_baseline`
plus direct inspection of the highest checkpoint's `programs/*.json` (true-latest found via trailing `_N` in the
path, not shell `sort`, which breaks on task names that contain underscores).

| Task | iters reached | best (vs seed `b_t`) | zero-score in latest checkpoint | verdict |
|---|---:|---|---:|---|
| circle_packing_rect | 80 | **0.0** (= seed) | 48/48 (100%) | **broken** |
| cloudcast | ~210 | **0.005260** (= seed, to 15 sig figs) | 0/191 | **stuck, not broken** |
| heilbronn_triangle | 200 | 0.4391 (seed 0) | 136/199 (68%) | ok, noisy |
| prism | 140 | 24.29 (seed 21.75, +12%) | 5/113 (4%) | healthy |
| signal_processing | 330 (still running) | 0.6807 (seed 0.5112, +33%) | 10/323 (3%) | healthiest |

### circle_packing_rect — every checkpointed program scores 0
Error breakdown (48 programs, checkpoint_80): 25 overlap, 6 timeout (hit the exact 370s=360+10 limit), 5
perimeter>4, 2 shape-mismatch crash, 2 `NameError` on an undefined helper (`generate_sparse_packing`,
`validate_and_repair` — diff left a call to a function the matching REPLACE never actually defined).
Checked: the overlap-failing programs DO contain repair/shrink code (grepped for it) — so this is not "the
repair step got diffed away," it's "the repair step the model writes doesn't actually make all pairs
non-overlapping" (tolerance/order-of-operations bugs in the repair itself). The prompt already explicitly says
"repair: shrink overlapping pairs and pull disks back inside a feasible box" and "aim for 90 seconds or less" —
so this isn't a missing-prompt-guidance problem, it's the 30B model failing to execute guidance it was already
given, on the hardest (63-dimensional, continuous, jointly-constrained) of the five tasks.

### cloudcast — stuck exactly on the seed, not broken
191 checkpointed programs (up to iter ~210): **185 score the *exact* seed value** `0.005259695838538239` to the
last digit; only 6 differ (5 slightly worse, 1 much worse); 0 crash/invalid. Checked these 185 are NOT literal
copies of `initial_program.py` — different code, identical score. `initial_program.py`'s `search_algorithm`
already runs exact `nx.dijkstra_path` per destination (provably cost-optimal *single*-path routing) and sends
every partition down it. The prompt already explicitly tells the model to do better — "Stripe different
partitions onto different high-throughput, low-cost paths... The seed sends every partition along the cheapest
src->dst shortest path independently. That duplicates work, ignores parallel disjoint paths" — so, like circle
packing, this is not a missing-prompt-hint problem. The model keeps regenerating algorithmically-equivalent
single-path code (refactors) despite being told the multi-path idea explicitly; the handful of times it did
deviate, it validated fine but scored worse, not better. Read this as a genuine negative result / difficulty
ceiling for this model+budget on cloudcast, not a bug to patch.

### heilbronn_triangle — working, with a specific recurring bug
68% of the retained 199-program checkpoint population scores 0, dominated by "point (x, y) is outside the
triangle" (missed projection after a perturbation) and one `NameError: name 'sqrt' is not defined` (wrote bare
`sqrt(...)` instead of `np.sqrt`/`math.sqrt` — diff-generation hallucinating an unimported name). Best 0.4391 is
in the same ballpark as the 50-iter pilot's 0.4562 at iter 49 (not a regression, just a different evolved search
trajectory over a longer horizon).

### Cross-cutting bug: orphaned-name errors from diff-based generation
Found in circle_packing_rect (`generate_sparse_packing`, `validate_and_repair`), heilbronn_triangle (`sqrt`),
and signal_processing (`process_signal`, `window_mean`) — i.e. 3 of 5 tasks. The SEARCH/REPLACE edit leaves a
call to a name that was never (re)defined — either a helper the model meant to add in a separate block that
didn't apply, or a plain hallucinated/forgotten import. This is a generation-mechanics failure mode, independent
of task-specific algorithm quality, and worth separating out from genuine logic bugs in any "failure category"
breakdown for the report.

### Methodology caveat for "valid-candidate rate"
The checkpoint population's zero-rate (circle 100%, heilbronn 68%) is **not** the same as per-iteration valid
rate (`analysis/parse_evox_log.py` reports iteration-level log-matched outcomes, e.g. heilbronn 91.4%). The
database keeps zero-score programs around in distinct MAP-Elites niches for diversity, so a late checkpoint's
population composition overstates how often *newly generated* candidates fail. Use the per-iteration log-matched
number for "valid-candidate rate," the checkpoint-population number only to characterize what's actually in the
gene pool at a point in time.

### EvoX meta-evolution (H1) at full switch_interval=50, real runs
Only cloudcast and signal_processing ran long enough to complete >=1 full meta-evolution window before being
stopped (heilbronn/prism/circle_packing were killed mid-window on their *first* trigger — expected: steady
improvement delays the stagnation trigger, so few total events happen over ~100-200 iterations at horizon 50).
- cloudcast: 2/2 completed windows **dead** (100%) — consistent with the task being stuck regardless of
  sampling strategy; EvoX's co-evolution can't help if candidate generation itself can't find a better program.
- signal_processing: 4 completed windows, 2 dead (50%) — same order of magnitude as the 50-iter pilot's 43% at
  horizon 5, now confirmed at the real horizon 50 used in the actual 500-eval runs. Good corroborating evidence
  for H1 at the scale that matters for the report.

### Suggested next actions
- circle_packing_rect, cloudcast: do not keep burning budget on these configs unchanged — both prompts already
  contain the right domain hint and the model still can't execute it after 80-210 evals. Worth reporting as a
  negative result (model/budget-limited, not a bug) rather than re-tuning the prompt further into "canned
  solution" territory.
- heilbronn_triangle: cheap, safe prompt tweak -- remind the model which sqrt is in scope (`np.sqrt`/`math.sqrt`)
  and to re-verify every point against the triangle inequality with the exact tolerance after any perturbation,
  since the current failure is almost entirely this one checkable thing.
- prism, signal_processing: no action needed, let them run / resume to 500.
- For the report's failure-category table: split "invalid algorithm/logic" from "diff-mechanics orphaned name"
  from "timeout" -- they have different fixes and different implications for the search-procedure contribution.

## Prompt fixes applied (2026-10-29 ~20:30 IST)

1. heilbronn_triangle/prompt.txt: added a note that only `np` is in scope (no bare `sqrt`) and reinforced
   re-checking/projecting every point back into the triangle immediately after any perturbation, not just
   once at the end -- targets the two recurring error classes from the health check ("point outside the
   triangle", `NameError: 'sqrt' is not defined`).
2. All 5 `problems/*/prompt.txt`: added one bullet to the (previously byte-identical across tasks) "HOW TO
   REPLY" block: every name a REPLACE block calls must already exist or be defined by an earlier block in the
   same reply; mentally apply all blocks and check for undefined names before answering. Targets the
   orphaned-name bug seen in circle_packing (`generate_sparse_packing`, `validate_and_repair`), heilbronn
   (`sqrt`), and signal_processing (`process_signal`, `window_mean`). Applied to all five (not just the three
   affected) since the instruction is generic SEARCH/REPLACE discipline, not task content -- keeps the
   "same code/config, only prompt differs" rule intact since it's identical text in all five files.

## `test_combined_score == combined_score` -- not a bug, not the val score

`Runner.run()` re-evaluates the best program once more at the end in `mode="test"` and stores the result as
`test_*` metrics (see `runner.py` "Re-evaluate best program in test mode"). But
`evaluation/evaluator.py::evaluate_program`'s docstring says outright: `mode: "train" or "test". **Ignored by
the Python evaluator** (the containerized evaluator passes it to evaluate.sh)`. None of our 5 evaluators branch
on `mode` -- they always run `evaluate(program_path)` which defaults to `split="train"`. So this second pass is
just the exact same train-split evaluation run again, deterministically, for every best program on every task --
`test_combined_score` will always equal `combined_score` here. It's a (currently redundant, since these
evaluators are deterministic) sanity re-score, **not** the validation-set number. The real val score only comes
from manually running `problems/<task>/evaluator.py <best_program> --split val`, per the assignment's "log on
train, select on val" setup.

## Shared vLLM across nodes (CPU-only evolution jobs)

Added:
- `--api-base` to `run_skydiscover.py` (uses `skydiscover.optimize.config.apply_overrides`, which already
  existed and correctly propagates to `llm.models` / `evaluator_models` / `guide_models`). `config.yaml` files
  are untouched -- this is an in-process override, applied identically for every task, so "same config" holds.
- `jobs/serve_shared_vllm.pbs`: GPU job that just runs `serve_qwen.sh`, confirms it answers on its own
  hostname (not just `localhost` -- checks this explicitly, since `serve_qwen.sh` needs `--host 0.0.0.0` for
  other nodes to reach it over LAN), writes `http://<hostname>:8000/v1` to `jobs/vllm_endpoint.txt`, then stays
  up.
- `jobs/run_evox_shared.pbs`: generic, parameterized by `qsub -v PROBLEM=<task>` (+ optional `CHECKPOINT`,
  `ITERS`, `OUTPUT`). No `:ngpus` in its `select` line. Polls `jobs/vllm_endpoint.txt`, waits for it to be
  live, then calls `run_skydiscover.py <task> --api-base <endpoint>`.

Open risk, not yet verified: `00_reference.pbs`'s own comment says the `standard_ext` queue "just insists on
ngpus=1" even for pure-CPU work. If `standard` behaves the same, these "CPU-only" jobs will still each reserve
a GPU slot and the only win is per-job startup time (no repeated model load) and better vLLM batching
throughput from 5 concurrent loops sharing one scheduler -- not GPU-node-count savings. Check
`qstat -f <jobid> | grep Resource_List` on an actual submission before claiming GPU savings in the report.
`jobs/evox_baseline/run_evox_*.pbs` (one GPU each) are left as-is; the shared-server path is the new,
not-yet-tried alternative.

## Resuming a stopped EvoX run

Added `--checkpoint <dir>` to `run_skydiscover.py` (it was missing; `Runner.run(checkpoint_path=...)` already
supported it, the wrapper just didn't expose it).

What resumes: the full scored solution population + iteration counter (`start_iteration = last_checkpoint + 1`,
seed not re-added/re-scored).

What does NOT resume (EvoX-specific): whatever LLM-evolved search/sampling strategy was active, the
stagnation counter, `_num_search_evolutions` -- these live only in `CoEvolutionController`'s memory and are
rebuilt from the stock strategy on a fresh process. So resuming keeps every program/score ever found but
restarts EvoX's meta-evolution clock.

Checkpoints are only every `checkpoint_interval=10` iterations (all 5 configs), so stopping mid-window loses up
to 9 iterations' worth of spent budget (programs still happened, just not snapshotted).

To actually resume (e.g. after `qdel <job>`):
1. `ls outputs/evox/<task>_baseline/checkpoints/` -> pick the highest `checkpoint_<N>`.
2. Resubmit with `--checkpoint $ROOT/outputs/evox/<task>_baseline/checkpoints/checkpoint_<N> --iterations <500-N>`.
   `--iterations` is iterations *from the resume point*, not an absolute target -- passing 500 again would run
   500 more on top of N.
3. `--output` must point at the same `..._baseline` dir so the run continues the same checkpoint/log history.

## Proposed Method(open for changes)
1. Guarded meta-loop
   - Dry-run each proposed strategy on a frozen snapshot of the population (0 evaluations).
   - Pass criteria: no exception, valid parent/operator/inspiration ids, time and token limits respected, not identical in behavior to the previous strategy.
   - On failure: one retry, then fall back to last good strategy. Log everything.
2. Validity-aware strategy score
   - score = progress_in_window * valid_rate_in_window  (normalize progress by |best - initial|)
3. Bandit controller (no-LLM alternative strategy)
   - Arms: local, structural, free-form.
   - Reward: valid(c) * max(0, f(c) - f(parent)) / (|f(best) - f(initial)| + eps).
   - Discounted or sliding-window Thompson sampling (rewards are sparse and non-stationary).
4. Same code and config for all five tasks; only prompts differ by task.

Run these exps:
1. Run EvoX and log
- fraction of strategies that crash or fail the dry-run criteria
- evaluations spent under each strategy; improvement per strategy
- valid-candidate rate by operator and by strategy version

Decision:
- High strategy failure -> guard has headroom (H1/H2 motivation).
- Low strategy failure -> pivot to bandit (H3) or window ablation (H4).

Report more than final best score(per candidate and per strategy):
- Candidate: run_id, seed, task, eval_idx, strategy_id, parent_id, inspiration_ids, operator, valid, failure_category, train_score, val_score (post-hoc only), reward, tokens_in/out, llm_calls, elapsed_time.
- Strategy: strategy_id, parent_strategy_id, proposed_at_eval, dry_run_passed, failure_reason, evals_used, best_delta, valid_rate, deployed (bool).
- Never let validation scores influence the search.

## Papers linking

SkyDiscover: evaluation framework / starter kit

        |

FunSearch / AlphaEvolve / OpenEvolve: basic LLM-evolution loop

        |

EvoX / ShinkaEvolve: improve the search process and efficiency

        |

Our contribution:

        |

GEPA: optional, improve or reflect on the prompt used by each operator(Future work)

## Reference seed scores `b_t`

These are `combined_score` of `problems/<task>/initial_program.py` on each split. Project PDF §5 uses them as the leaderboard baseline: a submission that only matches `b_t` scores **zero** after normalisation. Search must never use val; val is only for picking which logged train-best to submit. Higher raw `combined_score` is always better on these evaluators.

| Task | Split | n | n_failed | n_timeout | `b_t` = combined_score | What the seed is |
|---|---|---:|---:|---:|---:|---|
| prism | train | 50 | 0 | 0 | **21.749328844430007** | greedy KVPR placement |
| prism | val | 100 | 0 | 0 | **21.18794582535521** | same |
| cloudcast | train | 5 | 0 | 0 | **0.005259695838538239** | per-dest cheapest path, all partitions |
| cloudcast | val | 20 | 0 | 0 | **0.00950903654468921** | same |
| signal_processing | train | 5 | 0 | 0 | **0.5111644241612134** | weighted moving average, window 20 |
| signal_processing | val | 20 | 0 | 0 | **0.5078290200131361** | same |
| heilbronn_triangle | train (=val) | 1 | 0 | 0 | **0.0** | 11 points at the origin; valid, min area 0 |
| circle_packing_rect | train (=val) | 1 | 0 | 0 | **0.0** | 21 zero-radius circles; valid, sum r = 0 |

How to read later numbers in the report:

- Report **raw** `combined_score` and **gain over seed** `Δ = s − b_t`. On the two math tasks `b_t = 0`, so raw score is already the gain (and is already normalised to AlphaEvolve = 1.0 inside the evaluator).
- On prism / cloudcast / signal, `b_t > 0`. Beating the seed is the first useful claim; matching it is a leaderboard zero.
- Train vs val for the seed are close (prism 21.75 vs 21.19, signal 0.511 vs 0.508). Cloudcast val is *higher* than train (0.0095 vs 0.0053) because the 20 val configs include easier intra-cloud sets with scores ~0.027. Do not treat val > train as leakage on the seed.
- Heilbronn / circle have one instance; `--split val` is the same number. The reference job skipped those val rows on purpose.

Per-instance spread:

- Prism train instances in the printed head range ~15–35 (1/max KVPR). Seed never times out.
- Cloudcast train: intra-cloud ~0.006–0.007, inter-cloud ~0.003. Val has two easy `intra_aws` configs at 0.027.
- Signal: chirp is the weakest seed (~0.40), sinusoid/steps/random-walk ~0.55–0.58.
