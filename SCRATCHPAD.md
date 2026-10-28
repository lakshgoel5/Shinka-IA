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
Your contribution: select the edit operator online
        |
GEPA: optional, improve or reflect on the prompt used by each operator(Future work)