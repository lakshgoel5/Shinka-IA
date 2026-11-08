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