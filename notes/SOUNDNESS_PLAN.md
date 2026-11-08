# Soundness-aware search: plan (draft for approval)

Status: DRAFT, 2026-11-08. Nothing is built or submitted yet. Every line marked **OPEN** needs a decision.
Deadline: report, code and final submission 2026-11-17.

## 0. Goal and constraints
- Goal: better search results on the tasks by adding a soundness critic (ideas from AIScientist `thoughtlab`) to our EvoX
  harness. The evaluators are not changed.
- Rules from `project.pdf`:
  - Qwen3-Coder-30B only, temperature 0.99, top-p 0.95, max 8000 output tokens, 16k context. This applies to critic
    calls too.
  - 500 evaluations per run; critic and reflection calls are free in evaluations but use wall-clock: 5 h for
    cloudcast / signal / prism, 10 h for the math tasks.
  - Same search code and config on all 5 tasks; only prompts differ, and prompts must contain no outside code.
  - Training split for search, validation split only to select the submission.
  - Report needs: ≥3 seeds, one-component ablations, score-vs-evaluation curves, valid-candidate rate, and wall-clock,
    LLM calls and tokens per run.
- Login node: no CPU-heavy work. Analysis scripts and pilots run in the `debug` queue (≤30 min, free). Full runs use
  `standard_ext`, max 10 running.

## 1. What the existing runs say (2026-11-08 analysis)
- prism and circle reach 90% of their gain within 1–82 iterations. prism never reaches 500 iterations in 5 h. Most of
  the later iterations add little.
- heilbronn and half the signal runs still improve after iteration 400.
- cloudcast: one improvement in 6 runs.
- Only 10–35% of improvements came from the parent that was the best at that moment.
- Time per iteration: cloudcast 25 s (22 s LLM), signal 30 s (28 s LLM), with 3 arms sharing one GPU. Spare time
  allows about 0.2–0.5 extra Qwen calls per iteration if all 500 evaluations are kept.
- So the split between critic calls and iterations is a real trade-off, to be ablated later (section 6).

## 2. Decisions taken
| # | Decision |
|---|---|
| Model | The critic is Qwen only, on the same vLLM server, with the same fixed decoding settings |
| Base | Our EvoX harness, arm `valid` (screens, 8,250-token prompt cap, valid-only parents, bootstrap note) |
| Tasks | cloudcast and signal_processing first |
| Signal | Non-causal filters are allowed. The signal prompt will say so (**OPEN Q9**) |
| A1 | Critic form: (b) one call with three lenses vs (c) a plain soundness review. Settled by a small pilot comparison, then fixed |
| A2 | A short code-specific persona that keeps each lens's core move (not the thoughtlab text word for word) |
| A3 | One call, not staged |
| A4 | Critic reads: task `prompt.txt` rules + code (EVOLVE-BLOCK) + diff from parent + per-instance training feedback |
| A5 | Scores shown relative to the parent and the current best (e.g. "+45% vs parent, 3× best so far"), with a note that a score is not proof of soundness |
| A6 | JSON output: verdict HOLDS/BREAKS, severity 1–5, premise, risk, repair |
| A7 | Unreadable answer counts as HOLDS and is logged |
| A8 | One sample |
| A9 | One generic critic prompt for all tasks; task knowledge comes only from `prompt.txt` |
| Idea 6 | Only on structural / free-form edits. A separate idea call (≤150 words), then the critic, then a code call that receives the idea. On rejection: one retry with the critique, then a normal mutation. Rejection threshold is a hyperparameter (start: BREAKS with severity ≥4). One idea at a time |
| Idea 7 | Critique a program the first time it is picked as a parent, cached by ID. Put the top 1–2 risks and repairs into the prompt. Over the token cap, context programs are dropped first; count how often that happens. No critique of failed candidates |
| Idea 8 | Trigger: the scale-free stagnation test from `valid_stag`. The critic reads the best program plus a summary of the last N failures. Output: an "avoid assumption X" note in the next M prompts. Replaces EvoX's own strategy rewrite in this arm. Notes accumulate (at most 3) |
| Idea 5 | Runs after evaluation on each new best program only. Unsound = breaks a rule in `prompt.txt` or crashes on inputs the critic describes. BREAKS means the program is discarded (not a parent, not selectable) and kept in the log. Exploits will count as unsound once the updated evaluator arrives |
| Idea 11 | Per-instance score relative to the seed's score on that instance, averaged. Used for parent selection and for the top-k list sent to validation selection. Per-instance scores parsed from the evaluator's feedback text |
| Idea 2 | Separate prompt study, not part of the EvoX comparison. Audit our current prompts (with the hints) using a Claude Haiku subagent (no API calls); I review its suggestions thoroughly, then show you |
| H2 | Arms with similar load share a GPU; wall-clock is logged |
| H3 | Stop at 500 evaluations or the time limit, whichever comes first |
| H4–H6 | Pilots first, to fix hyperparameters and find bugs. Then 1 seed per arm with the same seed for all arms. The best arms (by validation score of the selected program) get more seeds |
| H7 | About 20 rejected candidates per run are evaluated outside the search, for analysis only, to measure the critic's accuracy |

## 3. How each idea plugs into the harness (proposal, **OPEN Q1**)
All ideas are opt-in `AHD_*` switches in `ahd/ahd_patches.py`, like the existing arms, plus one new module `ahd/critic.py`
(critic prompt, call, JSON parsing, logging). Hook points:
- Critic call: `C._call_llm` (the same vLLM client), logged as kind `critic`.
- Idea 7: wrap `C._build_prompt`; look up or create the parent's critique and append it to the user message.
- Idea 6: wrap `C._run_iteration` / `_build_prompt`. Before the code call, an idea call plus a critic call; the approved
  idea goes into the code prompt.
- Idea 8: our scale-free stagnation test (as in `valid_stag`) triggers a critic call on the best program; its note
  goes into `_build_prompt` for M iterations. EvoX's `_should_evolve_search` returns False in this arm.
- Idea 5: wrap the evaluator call in `_run_iteration`. When a child is a new best, run the critic; on BREAKS, give it a
  sentinel `soundness_reject` metric so it never becomes a parent or the best.
- Idea 11: wrap `db.sample` (as `valid` already does) to rank by the relative-to-seed score. `select_on_val.py` gets a
  `--rank relative` option for the top-k list.

## 4. Logging (every arm)
- `events.jsonl` gets `ev=critic` with: idea, program ID, prompt tokens, output characters, latency, verdict, severity,
  parse OK.
- Counters per run: critic calls, critic tokens, rejections, unreadable answers, prompt-cap drops, evaluations reached,
  wall-clock.

## 5. Experiment plan
1. **Pilot (debug queue, ≤30 min each, 1 GPU):** about 40 iterations per arm. Checks that it runs, measures critic
   latency, parse rate and rejection rate, and compares A1 (b) vs (c). Fix the hyperparameters (B4 threshold, M, N).
2. **Round 1 (standard_ext, 1 seed, same seed for all):** `valid` baseline, +5, +6, +7, +8, +11 on cloudcast and signal.
   12 runs = 4 GPU jobs (3 arms each).
3. **Round 2:** the best arms get 2 more seeds, then combinations, then all 5 tasks.
4. **Later:** ablation of the critic-call vs iteration split (section 6), and the idea 2 prompt study.

## 6. Critic calls vs iterations (later ablation)
Same arm at fixed wall-clock with different critic intensity, e.g. idea 7 on every parent vs on half of them, and a cap
of 250 / 500 evaluations. Measure validation score per hour. To be designed after round 1.

## 7. Open questions
- Q1 Hook points in section 3 OK?
- Q2 Pilot layout: 3 arms per debug job (about 40 iterations each), or 1 arm per job?
- Q3 Idea 8: M (how many prompts carry the note) and N (how many recent failures are summarised). Start at M=20, N=10?
- Q4 Idea 11: what to do when the seed scores 0 on an instance (ratio undefined). Cap the ratio, or use the difference instead?
- Q5 Idea 5: does a rejected new best also stop EvoX from counting it as progress (stagnation counter)?
- Q6 Do the critic calls run before the next iteration (simple, adds latency) or overlap with evaluation?
- Q7 Pilot iterations count toward nothing (they are separate runs). OK?
- Q8 Wait for the updated evaluator before round 1, or start pilots on the current one?
- Q9 Signal prompt edit "non-causal is allowed": applied to all arms including the baseline? (It changes the prompt used for the EvoX comparison.)
- Q10 Selection rule after round 1 if no arm beats the baseline on validation.
