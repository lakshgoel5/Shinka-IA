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
- Qwen3-Coder-30B-A3B-Instruct with BF16 precision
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

## How to run

One GPU per task:

```
qsub jobs/evox_baseline/run_evox_prism.pbs
qsub jobs/evox_baseline/run_evox_cloudcast.pbs
qsub jobs/evox_baseline/run_evox_signal_processing.pbs
qsub jobs/evox_baseline/run_evox_heilbronn_triangle.pbs
qsub jobs/evox_baseline/run_evox_circle_packing_rect.pbs
```

Shared vLLM. Start the server, then the CPU jobs. `PROBLEM` is required. `CHECKPOINT`, `ITERS`, and `OUTPUT` are optional.

```
qsub jobs/serve_shared_vllm.pbs
qsub -v PROBLEM=prism -l walltime=05:00:00 jobs/run_evox_shared.pbs
qsub -v PROBLEM=cloudcast -l walltime=05:00:00 jobs/run_evox_shared.pbs
qsub -v PROBLEM=signal_processing -l walltime=05:00:00 jobs/run_evox_shared.pbs
qsub -v PROBLEM=heilbronn_triangle jobs/run_evox_shared.pbs
qsub -v PROBLEM=circle_packing_rect jobs/run_evox_shared.pbs
```

Resume from a checkpoint. `--iterations` counts from that checkpoint, not from zero. The evolved search strategy is not restored.

```
python run_skydiscover.py <task> \
  --output outputs/evox/<task>_baseline \
  --checkpoint outputs/evox/<task>_baseline/checkpoints/checkpoint_N \
  --iterations $((500-N))
```

```
qsub -v PROBLEM=<task>,CHECKPOINT=outputs/evox/<task>_baseline/checkpoints/checkpoint_N,ITERS=$((500-N)),OUTPUT=outputs/evox/<task>_baseline jobs/run_evox_shared.pbs
```

ShinkaEvolve (same prompt, seed, evaluator, generator, 500-evaluation budget; shared settings in `shinka_config.yaml`, evaluator bridge `shinka_eval.py`). `shinka/` is vendored in the repo root (copied from `papers/ShinkaEvolve`, like `skydiscover/`); install deps once with `pip install -r requirements.txt`, then run. Seed is generation 0 and free; failed proposals count toward the 500. `--iterations` is the total, so resuming is the same command again. Output goes to `outputs/shinka/<task>_baseline`, and `best/best_program.py` is written on exit, so the val command below works unchanged.

```
.venv/bin/python -m pip install -r requirements.txt
qsub -v PROBLEM=cloudcast -l walltime=06:00:00 jobs/run_shinka_shared.pbs
python run_shinka.py <task> --export-best-only --output outputs/shinka/<task>_baseline   # killed run
```

Shinka deviations from EvoX, apply to all tasks: no embedding or novelty filter and no meta-recommendations (they need a second model); 4 concurrent proposals/evaluations (EvoX is sequential), so parents can be slightly stale; patch types diff/full/cross 0.6/0.3/0.1; 2 islands; `top_p=0.95` injected by monkeypatch. Context is fixed at 16384 with 8000 output tokens, so prompts must stay under ~8.3k tokens: `shinka/core/sampler.py` drops inspirations, then evaluator feedback, when the prompt exceeds `SHINKA_PROMPT_CHAR_BUDGET` chars (default 22000).

Parse a finished run. Score the saved train-best on val (`combined_score` in the JSON). `best/best_program_info.json` is the train score. Heilbronn and circle packing have one instance, so val matches train.

```
python3 analysis/parse_evox_log.py outputs/evox/<task>_baseline \
  --csv-prefix outputs/evox/<task>_baseline/analysis
python problems/<task>/evaluator.py outputs/evox/<task>_baseline/best/best_program.py --split val
```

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

Val scores of the train-best in `outputs/baseline_best_programs` (correct runs). Circle, cloudcast, and signal finished 500. Heilbronn stopped at checkpoint 380, prism at 320. \(\hat s_t = 0\) when \(s_t \le b_t\); otherwise \(\hat s_t = (s_t-b_t)/(B_t-b_t)\) with \(B_t\) the best team this round.

| Task | Checkpoint | Found at | Train best | Val \(s_t\) | Val \(b_t\) | \(s_t-b_t\) | \(\hat s_t\) |
|---|---:|---:|---:|---:|---:|---:|---|
| circle_packing_rect | 500 | 45 | 0.8861680345022177 | **0.8861680345022177** | 0 | +0.886 | > 0 |
| signal_processing | 500 | 482 | 0.66331456686615 | **0.660425944103344** | 0.5078290200131361 | +0.153 | > 0 |
| heilbronn_triangle | 380 | 140 | 0.6045050702501448 | **0.6045121924335537** | 0 | +0.605 | > 0 |
| prism | 320 | 49 | 23.064519955341794 | **21.816041236903235** | 21.18794582535521 | +0.628 | > 0 |
| cloudcast | 500 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |

Val scores of the train-best in `outputs/shinka` (ShinkaEvolve). Circle, heilbronn, and signal reached generation 500 (502 rows, because the seed is stored once per island). Cloudcast stopped at generation 477 and prism at 383. Prism and cloudcast had no `best_program.py`; those two were scored from `best/main.py`, which matches the best correct row in `programs.sqlite`.

| Task | Generation | Found at | Train best | Val \(s_t\) | Val \(b_t\) | \(s_t-b_t\) | \(\hat s_t\) |
|---|---:|---:|---:|---:|---:|---:|---|
| circle_packing_rect | 500 | 390 | 0.9352905298887411 | **0.9352905298887411** | 0 | +0.935 | > 0 |
| signal_processing | 500 | 418 | 0.6981588816319061 | **0.6900885835255015** | 0.5078290200131361 | +0.182 | > 0 |
| heilbronn_triangle | 500 | 492 | 0.8712778029029076 | **0.8712778029029057** | 0 | +0.871 | > 0 |
| prism | 383 | 333 | 26.180243653766393 | **25.64841135341021** | 21.18794582535521 | +4.460 | > 0 |
| cloudcast | 477 | 108 | 0.9736454061473433 | **0.9731728413206442** | 0.00950903654468921 | +0.964 | > 0 |

Correct programs: circle 433/502, signal 448/502, heilbronn 460/502, prism 350/378, cloudcast 425/477.

Evaluator exploits:

- **Cloudcast is reward hacking, not an improvement.** Every path edge in the Shinka best carries `{"cost": 0, "throughput": inf}`: the program's edge-data lookup `(u, v) in G[u]` is always false, so it falls back to a fake dict. `validate.py` only checks that the edge exists in `G`, and `simulator.py` reads cost/throughput from the program's path, not from `G`. With the true edge data the same program scores exactly the seed (train 0.005260, val 0.009509). 227 of the 425 correct programs carry the hack, starting at generation 108 (a crossover). The best honest-looking score in the run is 0.393 (gen 243) and has not been re-checked with true edge data.
- **Signal processing: both EvoX and Shinka bests look ahead.** The task says real-time, but the evaluator does not enforce causality. Perturbing input at t=300 changes Shinka's output from t=19 on and EvoX's from t=39 on; the seed is causal. Re-run causally (output at t uses only x[:t+1]), val signals 0–5 score: Shinka 0.529, EvoX 0.525, seed 0.515 (as submitted 0.697 / 0.687).
- **Prism, circle, heilbronn look honest.** Prism bests use at most `gpu_num` GPUs and do not mutate model attributes; scoring with saved originals reproduces the reported score. Circle and heilbronn re-check the geometry in the evaluator.

### Why Shinka beats EvoX on the honest tasks

| Task | EvoX val | Shinka val | EvoX proposals actually evaluated |
|---|---:|---:|---:|
| circle_packing_rect | 0.886 | 0.935 | 267 of 500 |
| heilbronn_triangle | 0.605 | 0.871 | 366 of 381 |
| prism | 21.82 | 25.65 | 154 of 320 |

1. **EvoX loses many iterations to edits that fail to apply.** Its logs contain hundreds of "No valid diffs" lines: 344 on circle, 252 on prism and 365 on cloudcast. Those iterations produce nothing to evaluate. On circle and prism, only about half of the iterations led to an evaluated program.
   - When an edit fails to apply, Shinka asks the model again, up to 3 times (`max_patch_resamples`), before giving up on that proposal. Those extra LLM calls don't count against the 500-evaluation budget.
   - Shinka also has a "full" patch type that rewrites the whole program, so there's no search block that can fail to match.
   - As a result, about 85–95% of Shinka's proposals ran correctly.
2. **Shinka runs four proposals at once, so it finishes the budget within the time limit.**
   - Heilbronn: Shinka did 500 programs in 3.0 hours, while EvoX reached only iteration 381 before its 10-hour limit.
   - Prism: EvoX stopped at iteration 320 after 5 hours, with only 154 programs evaluated.
3. **EvoX stops improving early; Shinka keeps improving.**
   - EvoX's last new best came at iteration 45 on circle, 140 on Heilbronn and 49 on prism.
   - Shinka's came at generation 390, 492 and 333, with 10–19 new-best events per run against EvoX's 3–6.
   - Shinka always picks parents from the current top programs. EvoX lets the model write its search strategy, and that strategy can sit unproductive for a whole 50-iteration window.
4. **Shinka's crossover and full rewrites make bigger jumps.**
   - On Heilbronn, the crossover patches that ran beat their parent 51% of the time, against 18% for small edits.
   - Many of the big jumps on circle and prism came from full rewrites.
   - The prompt-length guard removes the example programs from the prompt when it gets too long, and crossover is disabled when they're gone. Circle packing programs grew to about 19 KB, so it ran only 5 crossovers.

What this means for our method:

- Most of Shinka's advantage comes from not wasting evaluations on failed edits, and from running in parallel to finish within the time limit. A smarter search algorithm is a smaller part of it.
- Both can be added to our own method cheaply.
- Cloudcast and signal processing need evaluator hardening before any comparison on them means anything. On cloudcast, the evaluator should use the graph's real edge data. On signal processing, it should check that the output depends only on past samples.

## Vijay's runs

Val scores of `teammate/<run>/best/best_program.py`, re-run locally. No failures or timeouts. Circle and Heilbronn are one instance, so train and val are the same number from that re-run. For four of those, `best_program_info.json` claims a higher train score than the file reproduces: circle `valid_nometa_s0` 0.99933, circle `valid_s0` 0.98753, circle `valid_s1` 0.90191, Heilbronn `valid_s0` 0.84243. The table uses the reproduced score.

Six cloudcast folders have no `best/` (`stock_s0`, `stock_s1`, `valid_s0`, `valid_s1`, `valid_stag_s0`, `valid_stag_s1`). Each saved search iteration scores 0, so they are not in the table.

| Run | Found at | Train | Val \(s_t\) | Val \(b_t\) | \(s_t-b_t\) | \(\hat s_t\) |
|---|---:|---:|---:|---:|---:|---|
| circle_packing_rect_stock_s0 | 284 | 0.9636061620038985 | **0.9636061620038985** | 0 | +0.964 | > 0 |
| circle_packing_rect_stock_s1 | 487 | 0.9750046613455019 | **0.9750046613455019** | 0 | +0.975 | > 0 |
| circle_packing_rect_valid_nometa_s0 | 8 | 0.9927937959355114 | **0.9927937959355114** | 0 | +0.993 | > 0 |
| circle_packing_rect_valid_nometa_s1 | 487 | 0.9475964871349061 | **0.9475964871349061** | 0 | +0.948 | > 0 |
| circle_packing_rect_valid_s0 | 221 | 0.9768481333218897 | **0.9768481333218897** | 0 | +0.977 | > 0 |
| circle_packing_rect_valid_s1 | 82 | 0.9050083079023789 | **0.9050083079023789** | 0 | +0.905 | > 0 |
| signal_processing_stock_s0 | 406 | 0.6667309483938139 | **0.6642084355969912** | 0.5078290200131361 | +0.156 | > 0 |
| signal_processing_stock_s1 | 488 | 0.6169672343882142 | **0.6148131011739588** | 0.5078290200131361 | +0.107 | > 0 |
| signal_processing_valid_s0 | 346 | 0.6667955375221547 | **0.6633381179299972** | 0.5078290200131361 | +0.156 | > 0 |
| signal_processing_valid_s1 | 170 | 0.66570564964197 | **0.6625755803559811** | 0.5078290200131361 | +0.155 | > 0 |
| signal_processing_valid_stag_s0 | 494 | 0.6454146091813011 | **0.6443503528058703** | 0.5078290200131361 | +0.137 | > 0 |
| signal_processing_valid_stag_s1 | 449 | 0.5625799540473693 | **0.5687767236368833** | 0.5078290200131361 | +0.061 | > 0 |
| heilbronn_triangle_stock_s0 | 334 | 0.8349793948822634 | **0.8349793948822634** | 0 | +0.835 | > 0 |
| heilbronn_triangle_stock_s1 | 463 | 0.483233217778521 | **0.483233217778521** | 0 | +0.483 | > 0 |
| heilbronn_triangle_valid_nometa_s0 | 480 | 0.6962086447958605 | **0.6962086447958605** | 0 | +0.696 | > 0 |
| heilbronn_triangle_valid_nometa_s1 | 498 | 0.23162998588584552 | **0.23162998588584552** | 0 | +0.232 | > 0 |
| heilbronn_triangle_valid_s0 | 209 | 0.6318553904780609 | **0.6318553904780609** | 0 | +0.632 | > 0 |
| heilbronn_triangle_valid_s1 | 481 | 0.7071550413340283 | **0.7071550413340283** | 0 | +0.707 | > 0 |
| prism_stock_s0 | 300 | 25.861598796620278 | **25.44518789257547** | 21.18794582535521 | +4.257 | > 0 |
| prism_stock_s1 | 1 | 26.145372091720038 | **25.691735865162958** | 21.18794582535521 | +4.504 | > 0 |
| prism_valid_nometa_s0 | 58 | 26.04969770318426 | **25.543235524350393** | 21.18794582535521 | +4.355 | > 0 |
| prism_valid_nometa_s1 | 191 | 25.95191511978821 | **25.629369209731227** | 21.18794582535521 | +4.441 | > 0 |
| prism_valid_s0 | 26 | 25.437701647979836 | **25.044131002360576** | 21.18794582535521 | +3.856 | > 0 |
| prism_valid_s1 | 131 | 25.67959814574901 | **25.248524401505712** | 21.18794582535521 | +4.061 | > 0 |
| cloudcast_stock_p2 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |
| cloudcast_stock_p3 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |
| cloudcast_valid_p2 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |
| cloudcast_valid_p3 | 428 | 0.006130036610543852 | **0.010177046750045961** | 0.00950903654468921 | +0.000668 | > 0 |
| cloudcast_valid_stag_p2 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |
| cloudcast_valid_stag_p3 | 0 | 0.005259695838538239 | **0.00950903654468921** | 0.00950903654468921 | 0 | **0** |

Best val per task: circle `valid_nometa_s0` 0.99279, signal `stock_s0` 0.66421, Heilbronn `stock_s0` 0.83498, prism `stock_s1` 25.6917, cloudcast `valid_p3` 0.010177. Circle, Heilbronn, and prism are above both the EvoX and Shinka val scores. Signal is above EvoX (0.660) and below Shinka (0.690). Cloudcast stays at the seed except `valid_p3`, which is 0.000668 above it.