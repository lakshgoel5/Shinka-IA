# Failure modes

Same generator on both systems: Qwen3-Coder-30B-A3B. Counts match `ideation.md`. SkyDiscover is the EvoX run in `outputs/baseline_best_programs`. Shinka is `outputs/shinka`.

## The model writes a bad edit

These draws never become a useful new program.

A draw is one call to the model that asks for a new program. It counts whether or not that call becomes an evaluated program.

**No SEARCH block.** SkyDiscover asks only for diffs. The response has no `SEARCH`/`REPLACE` block, so nothing is evaluated in most of the draws. Statistically: Circle 228 of 507 draws, cloudcast 231 of 504, prism 164 of 322. Heilbronn is fine (12 of 382). Shinka diffs fail this way less often: prism 84, cloudcast 34, signal 29, circle 21, Heilbronn 0.

**Full rewrite with no closed code fence.** For `full` and `cross`, Shinka keeps only the text between a ` ```python ` line and a closing ` ``` `. On 449 rejected draws the fence never closes. 323 of them open ` ```python `, write the program, and end the block with `</CODE>` instead of ` ``` `. 114 answer with a diff instead. 13 have neither. Circle 155, prism 166, cloudcast 92, signal 35, Heilbronn 1. This is Shinka's main parse failure. Of those whose path type was `diff`, and not `full` and `cross`, once a diff actually contains a `SEARCH`/`REPLACE` block, it applies about 95% of the time. So the main parse failure is the missing closing fence.

**Empty completion.** The model returns nothing. Shinka: circle 59, prism 44, cloudcast 27, signal 18, Heilbronn 0. SkyDiscover LLM errors before a response: circle 8, cloudcast 6, others 0.

**SEARCH text is not in the parent.** The block parses, then does not match. SkyDiscover signal 71 of 502 draws. Other SkyDiscover runs are 3–5. Shinka: cloudcast 18, circle 17, prism 16, Heilbronn 11, signal 5. SkyDiscover does not separate this from a true no-op. Both leave the parent unchanged.

**Copy of the parent, or of a program already stored.** SkyDiscover refuses to store a child equal to its parent, so stored null-deltas are 0. Shinka still evaluates a few: circle 13 of 500, Heilbronn 3, prism 3, cloudcast 2, signal 1. Exact copies of some earlier program: SkyDiscover signal 52 of 366, Shinka circle 35 of 500, Shinka Heilbronn 17 of 500. The other runs are under 8.

## The search stops moving

**Best score arrives early, then the budget is idle.** Share of evaluated programs that come after the last new best:

| Task | SkyDiscover | Shinka |
|---|---:|---:|
| circle | 84% (best at 45 / 500) | 22% (best at 390 / 500) |
| cloudcast | 100% (never beats the seed) | 77% (only jump at 108) |
| heilbronn | 62% (best at 140 / 380) | 2% (best at 492 / 500) |
| prism | 68% (best at 49 / 320) | 11% (best at 333 / 383) |
| signal | 3% (best at 482 / 500) | 16% (best at 418 / 500) |

SkyDiscover circle, prism, and Heilbronn do most of their improving in the first part of the run. Circle has the whole gain by iteration 16. Prism has 96% of it by iteration 2. Shinka Heilbronn, prism, signal, and circle are still finding better programs late.

**One parent is reused.** Shinka's most-used parent has 5–10 children. SkyDiscover is similar except signal, where one parent has 140 of 366 children (38%) and the top five parents have 61%. Children taken from a program that is currently tied for best: SkyDiscover signal 48%, Shinka circle 39%, Shinka cloudcast 86%. Other runs are 4–22%.

# Categories

## A. Generator waste
Symptom: valid_rate, diff_applies

Root cause: prompt doesn't give the model enough structural guidance to write correct diffs/code

Relevant research question: "Getting the most out of a weak generator"

Stats: 
- Shinka has good stats of diff applies, above 0.8 in all problems
- Skydiscover face issue: circle, cloudcast, prism has around 0.5 only -> main issue in evox
- Shinka and Skydiscover both face issues in valid rate, and it is highly problem dependent, which I didnt expect
- heilbronn_triangle and signal_processing has so high valid rates, other problems dont.
- Why? Heilbronn is the only task whose program stays small enough for the model to finish the edit. The reply instructions are the same on all five tasks.
- On Shinka, a Heilbronn program stays around 6,000–8,000 characters. Circle, prism, and cloudcast grow to 13,000–19,000.
- Long solution might be an issue, but other thing to notice is 8000 output tokens cap.
- What they do hit is 16384. On circle, a late prompt is about 14,500 tokens, so about 1,900 are left for the reply. 48 accepted circle diffs stop at exactly input + output = 16384. The same thing happens for 57 prism diffs, 30 cloudcast diffs, and 14 signal diffs. Heilbronn never does this: its prompt stays around 7,000–9,000 tokens, so roughly 7,000 tokens are still free, and a full rewrite only needs about 2,000.
- The prompt itself is already over 16384, vLLM returns a 400, and the saved text is empty. The log says the prompt "exceeds this limit even without any output tokens." That is 59 circle calls, 44 prism, 27 cloudcast, and 18 signal. Heilbronn has none.

After a run based on limiting the context following these rules (Shinka only, same seed, generator, and 500 evaluations, one run per task):
- Keep the prompt under 13,384 input tokens, so at least about 3,000 tokens stay free for the reply.
- If the prompt is over that, drop things in this order and stop at the first level that fits:
  1. Drop the oldest history programs, one at a time, keeping at least the newest one.
  2. Keep all history, but shrink each entry to one line.
  3. Drop history and keep only the last error.
  4. Drop history and error. Keep only the instructions and the current program.
  5. Cut the current program itself (circle 1 time, prism 4 times).
- The instructions and the current program are never dropped, because a diff needs the exact text to match.
- A crossover call whose second program does not fit becomes a diff. This happened 54 times on circle, 23 on prism, 23 on cloudcast, 8 on signal, and never on Heilbronn.

How often each rule was the one that made the prompt fit (one count per model call):

| Rule | circle | cloudcast | prism | signal | Heilbronn |
|---|---:|---:|---:|---:|---:|
| 0. No trimming needed | 24 | 88 | 21 | 79 | 495 |
| 1. Drop oldest history programs | 45 | 217 | 171 | 283 | 11 |
| 2. Shrink each history entry to one line | 417 | 193 | 282 | 104 | 0 |
| 3. Keep only the last error | 9 | 24 | 22 | 41 | 0 |
| 4. Instructions and current program only | 54 | 23 | 27 | 8 | 0 |
| 5. Cut the current program | 1 | 0 | 4 | 0 | 0 |
| Total calls | 550 | 545 | 527 | 515 | 506 |

- Circle needed rule 2 on 76% of calls, and prism on 54%. Cloudcast and signal mostly needed rule 1 (40% and 55%). Heilbronn needed nothing on 98% of calls.
- Rules 3 to 5 are rare (at most 10% of calls, circle 64 of 550), so prompts almost never got that bare.
- A rule that would give the same prompt as the one before it is skipped, for example rule 3 when there is no error to keep.

Results (calls that became an evaluated program, divided by all model calls):

| Task | Before | After | Wasted calls before | Wasted calls after |
|---|---:|---:|---:|---:|
| circle | 0.688 | 0.909 | 252 | 50 |
| cloudcast | 0.763 | 0.917 | 171 | 45 |
| prism | 0.571 | 0.949 | 310 | 27 |
| signal | 0.860 | 0.971 | 87 | 15 |
| Heilbronn | 0.998 | 0.988 | 12 | 6 |

- Empty replies are gone on every task (before: circle 59, prism 44, cloudcast 27, signal 18).
- Unclosed code fences fell from 155 to 20 on circle and from 166 to 6 on prism.
- Every prompt now fits. Failures no longer climb late in the run. In the last quarter they fell from 38% to 11% on circle, 50% to 5% on cloudcast, 69% to 4% on prism, and 36% to 2% on signal.
- Heilbronn is the control. 495 of its 506 prompts stayed full size, and its rate did not change.

`So this issue is solved` for wasted calls. It is not solved for score: the best programs are the same as before within noise (circle 0.938 vs 0.935, prism 25.40 vs 25.65, signal 0.684 vs 0.690, cloudcast 0.0111 vs seed 0.0095). Two small problems remain. About 15–36 calls per task still have a `SEARCH` block whose text is not in the parent. Cutting history also seems to leave more programs that run but are scored wrong (signal 448 to 375 correct, cloudcast 425 to 372).

## B. Premature stagnation

Symptom: last_improvement_iter < 30% of budget spent

Root cause: population collapses to one attractor; no diversity mechanism

Relevant RQ: "Diversity and stagnation"

Mainly in SkyDiscover

`Idea Discarded`

## C. Context blindness
Symptom: same error types repeat across many iterations

Root cause: error feedback not in prompt, or model ignores it

Relevant RQ: "Context and feedback"

| Run |	Error that keeps repeating |	Last quarter of the run |
| --- | --- | --- |
| SkyDiscover prism |	no SEARCH block |	79% of calls |
| SkyDiscover circle |	no SEARCH block |	56% |
| SkyDiscover cloudcast |	no SEARCH block |	50% |
| SkyDiscover signal |	SEARCH text not in the parent |	43% |
| Shinka prism |	unclosed fence, then missing SEARCH block |	30% and 26% |
| Shinka cloudcast |	unclosed fence |	24% |
| Shinka circle |	unclosed fence |	21% |

Heilbronn stays near zero failures the whole way, on both systems. 

Shinka retries with a fresh prompt, so the old error is not shown again. 

SkyDiscover does show the error on the retries inside one iteration, and the same miss still happens.

After the context-limiting run described in A (Shinka only, one run per task), the repeating late errors are gone:

| Task | Failed calls in the last quarter, before | After | Main error left |
|---|---:|---:|---|
| circle | 38% | 11% | missing `SEARCH` block 6%, `SEARCH` text not in parent 3% |
| cloudcast | 50% | 5% | `SEARCH` text not in parent 5% |
| prism | 69% | 4% | `SEARCH` text not in parent 4% |
| signal | 36% | 2% | `SEARCH` text not in parent 2% |
| Heilbronn | 1% | 0% | none |

The failure rate also stays flat over the four quarters now (circle 10%, 10%, 5%, 11%). It used to climb as the prompt grew.

`So this issue is solved` for Shinka. It was caused by the prompt filling the 16,384-token window, not by the model ignoring errors. Shinka still starts each retry from a fresh prompt (`max_patch_attempts: 1`), so a past error is never shown again, and this run does not test whether the model reads error feedback. SkyDiscover was not rerun.

## D: Overfitting

Symptom: train score >> val score for selected program

Root cause: selection based on train, no held-out check during search

Relevant RQ: "Generalization during search"

Circle and Heilbronn are one instance, so train and val match

SkyDiscover prism is the exception: train rises by 1.32 and val by 0.63.

`Idea Discarded`

## E: Experience Amnesia
Symptom: high repeat_edit_rate, model re-discovers same edits

Root cause: no memory of what has already been tried

Relevant RQ: "Reusing experience within a run"

- Only skydiscover signal: Exact copies of a program already stored are 52 of 366 there (14%)
- Shinka circle is next, at 35 of 500 (7%). 
- Every other run is under 4%

`Idea Discarded`

# Shinka evaluation results, before and after limiting the context

Best program by train score in each run, scored on train and on val. "Before" is `outputs/shinka/<task>_baseline`. "After" is `outputs/shinka/<task>_budget` (programs in `outputs/shinka/budget_best`). One run per task, so differences of a few percent are within noise.

| Task | Before: train | Before: val | After: train | After: val | Seed val |
|---|---:|---:|---:|---:|---:|
| circle_packing_rect | 0.9353 | 0.9353 | 0.9379 | 0.9379 | 0 |
| cloudcast | 0.9736(reward hacked) | 0.9732(reward hacked) | 0.00813(not reward hacked but improved) | 0.0111(not reward hacked but improved) | 0.00951 |
| heilbronn_triangle | 0.8713 | 0.8713 | 0.7015 | 0.7015 | 0 |
| prism | 26.1802 | 25.6484 | 25.7159 | 25.3971 | 21.1879 |
| signal_processing | 0.6982 | 0.6901 | 0.7034 | 0.6839 | 0.5078 |

- Circle and Heilbronn have one instance, so train and val are the same number.
- Cloudcast before is the zero-cost edge hack. It is not a real gain, which is why it drops. The 0.0111 after is a real gain over the seed.
- Signal scores in both runs use a non-causal filter, so they are overstated.
- Waste went down a lot (see A), but the best scores did not move beyond noise. Heilbronn changed by 0.17 even though the context limit hardly touched it, which shows how large run-to-run noise is.

# What next?

## Problems
1. Crossover is the best operator, but it’s barely used.
2. Full vs diff is task-dependent. Full wins on circle and prism, and looses on the other three. That argues for adaptive operator choice over a fixed mix
3. A tie at the top means many programs reached the same score, so the lineage has plateaued at one algorithm’s ceiling. The same-score programs are essentially duplicates, but selection treats them as separate candidates. Tied-at-top parents are almost pure waste.

## Experiemnts
1. Paradigm-diverse initialization
2. Family-forcing rewrite operator