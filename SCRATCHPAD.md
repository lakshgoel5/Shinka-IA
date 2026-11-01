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

Shinka deviations from EvoX, apply to all tasks: no embedding or novelty filter and no meta-recommendations (they need a second model); 4 concurrent proposals/evaluations (EvoX is sequential), so parents can be slightly stale; patch types diff/full/cross 0.6/0.3/0.1; 2 islands; `top_p=0.95` injected by monkeypatch.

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

How to read later numbers in the report:

- Report **raw** `combined_score` and **gain over seed** `Δ = s − b_t`. On the two math tasks `b_t = 0`, so raw score is already the gain (and is already normalised to AlphaEvolve = 1.0 inside the evaluator).
- On prism / cloudcast / signal, `b_t > 0`. Beating the seed is the first useful claim; matching it is a leaderboard zero.
- Train vs val for the seed are close (prism 21.75 vs 21.19, signal 0.511 vs 0.508). Cloudcast val is *higher* than train (0.0095 vs 0.0053) because the 20 val configs include easier intra-cloud sets with scores ~0.027. Do not treat val > train as leakage on the seed.
- Heilbronn / circle have one instance; `--split val` is the same number. The reference job skipped those val rows on purpose.

Per-instance spread:

- Prism train instances in the printed head range ~15–35 (1/max KVPR). Seed never times out.
- Cloudcast train: intra-cloud ~0.006–0.007, inter-cloud ~0.003. Val has two easy `intra_aws` configs at 0.027.
- Signal: chirp is the weakest seed (~0.40), sinusoid/steps/random-walk ~0.55–0.58.
