# Generator health

Same generator on both systems: Qwen3-Coder-30B-A3B. SkyDiscover numbers are from `outputs/baseline_best_programs` (the `outputs/evox` tree on the server). Shinka numbers are from `programs.sqlite` plus `outputs/shinka/tar/shinka_generator_attempts.tar.gz` (3,183 draws, and 4 terminal `failure.json` files, all on prism).

Definitions:

- **Valid candidate rate.** Parseable draws / all draws, including retries that never became a program.
- **Diff-applies rate.** Draws whose patch applied cleanly / draws whose patch type was `diff`. SkyDiscover only emits diffs, so this denominator is every draw.
- **Null-delta.** Evaluated program identical to its parent.
- **Exact repeat.** Evaluated program identical to some program already in the population.

A draw is parseable when the response has the shape that patch type asked for: a `SEARCH`/`REPLACE` block for `diff`, a fenced Python program for `full` and `cross`. SkyDiscover's "parsed but did not apply" lines (`none matched parent solution`) count as parseable and as a failed apply. Those lines do not separate a missed `SEARCH` block from a true no-op.

## Rates

| Task | System | Draws | Valid | Diff-applies | Null-delta | Exact repeat |
|---|---|---:|---:|---:|---:|---:|
| circle_packing_rect | SkyDiscover | 507 | 0.535 | 267/507 = 0.527 | 0/267 = 0 | 1/267 = 0.004 |
| circle_packing_rect | Shinka | 752 | 0.688 | 430/510 = 0.843 | 13/500 = 0.026 | 35/500 = 0.070 |
| cloudcast | SkyDiscover | 504 | 0.530 | 264/504 = 0.524 | 0/264 = 0 | 0/264 = 0 |
| cloudcast | Shinka | 646 | 0.763 | 321/384 = 0.836 | 2/475 = 0.004 | 7/475 = 0.015 |
| heilbronn_triangle | SkyDiscover | 382 | 0.969 | 365/382 = 0.955 | 0/365 = 0 | 1/365 = 0.003 |
| heilbronn_triangle | Shinka | 512 | 0.998 | 281/292 = 0.962 | 3/500 = 0.006 | 17/500 = 0.034 |
| prism | SkyDiscover | 322 | 0.491 | 154/322 = 0.478 | 0/154 = 0 | 0/154 = 0 |
| prism | Shinka | 686 | 0.571 | 308/436 = 0.706 | 3/376 = 0.008 | 3/376 = 0.008 |
| signal_processing | SkyDiscover | 502 | 0.871 | 366/502 = 0.729 | 0/366 = 0 | 52/366 = 0.142 |
| signal_processing | Shinka | 587 | 0.860 | 324/369 = 0.878 | 1/500 = 0.002 | 3/500 = 0.006 |

Shinka's valid rate averaged per generation, with each generation weighted equally, is higher than the per-draw rate, because a generation that fails twice and then succeeds is one generation rather than three draws: circle 0.829, cloudcast 0.897, Heilbronn 0.999, prism 0.786, signal 0.942.

SkyDiscover stores a null-delta of 0 because it refuses to insert a child that equals its parent. Those attempts are the apply-misses in the next table.

## Why draws failed

SkyDiscover. Every proposal is a diff. `No SEARCH block` is `No valid diffs found`. `SEARCH missed` is `none matched parent solution`. `LLM error` is an exception before a response was parsed.

| Task | Applied | No SEARCH block | SEARCH missed | LLM error |
|---|---:|---:|---:|---:|
| circle_packing_rect | 267 | 228 | 4 | 8 |
| cloudcast | 264 | 231 | 3 | 6 |
| heilbronn_triangle | 365 | 12 | 5 | 0 |
| prism | 154 | 164 | 4 | 0 |
| signal_processing | 366 | 65 | 71 | 0 |

Shinka. `Full, no code fence` is a `full` or `cross` draw whose response had no fenced Python program. `Diff, no SEARCH block` is `No changes applied`. `Empty` is a null completion. `SEARCH missed` is a parsed diff whose `SEARCH` text was not in the parent.

| Task | Applied | Full, no code fence | Diff, no SEARCH block | Empty | SEARCH missed |
|---|---:|---:|---:|---:|---:|
| circle_packing_rect | 500 | 155 | 21 | 59 | 17 |
| cloudcast | 475 | 92 | 34 | 27 | 18 |
| heilbronn_triangle | 500 | 1 | 0 | 0 | 11 |
| prism | 376 | 166 | 84 | 44 | 16 |
| signal_processing | 500 | 35 | 29 | 18 | 5 |

Once a Shinka diff contains a `SEARCH`/`REPLACE` block, it applies on 0.95–0.98 of those draws (circle 430/447, cloudcast 321/339, Heilbronn 281/292, prism 308/324, signal 324/329). The generator's losses are format failures. Heilbronn almost never fails to parse (511/512). Prism is the weak run, and circle spends many draws on full rewrites the model does not wrap in a code fence. SkyDiscover has the same shape except on signal processing, where 71 parsed diffs do not apply, and 52 evaluated programs are exact copies of an earlier program.

# Search dynamics

Training scores only. Validation was scored for the final train-best, not at every iteration, so there is no train/val curve.

## When the best score stops moving

| Task | System | Last new best | Programs evaluated after that | Gain in the first 20% of programs |
|---|---|---:|---:|---|
| circle | SkyDiscover | 45 / 500 | 84% | all of it, by iteration 16 |
| circle | Shinka | 390 / 500 | 22% | 94%, then one jump at 390 |
| cloudcast | SkyDiscover | never | 100% | none; stays at the seed |
| cloudcast | Shinka | 108 / 477 | 77% | one jump, the zero-cost hack |
| heilbronn | SkyDiscover | 140 / 380 | 62% | 71% |
| heilbronn | Shinka | 492 / 500 | 2% | 65%, still improving at the end |
| prism | SkyDiscover | 49 / 320 | 68% | 96%, mostly by iteration 2 |
| prism | Shinka | 333 / 383 | 11% | 90% by generation 22, small steps after |
| signal | SkyDiscover | 482 / 500 | 3% | none early; best is near the end |
| signal | Shinka | 418 / 500 | 16% | about half, keeps improving until 418 |

SkyDiscover circle, Heilbronn, prism, and cloudcast find their best early, then sit still. SkyDiscover signal keeps improving until the end. Shinka keeps finding better programs late on circle, Heilbronn, prism, and signal.

## Do the scores collapse?

The spread of all stored scores does not shrink. The number of different scores goes up (SkyDiscover circle 48 → 166, Shinka Heilbronn 82 → 329). The top 10 scores do pull together. Standard deviation of the top 10, from the first quarter of the run to the end:

| Task | SkyDiscover | Shinka |
|---|---:|---:|
| circle | 0.018 → 0.004 | 0.013 → 0.010 |
| cloudcast | 0 the whole way (only 2 scores) | 0.39 → 0 (10 scores) |
| heilbronn | 0.109 → 0.036 | 0.038 → 0.001 |
| prism | 0.84 → 0.11 | 0.072 → 0.010 |
| signal | 0.004 → 0.001 | 0.012 → 0.005 |

Cloudcast is the flat one. SkyDiscover never leaves the seed. Shinka's top 10 become the same score after the generation-108 hack.

## Is one parent used too often?

Shinka does not stick to one parent. The most-used parent has 6, 5, 10, 8, and 9 children on circle, cloudcast, Heilbronn, prism, and signal. SkyDiscover is similar, except signal, where one parent has 140 of 366 children (38%) and the top five have 61%.

Children whose parent is currently tied for best: SkyDiscover signal 48%, Shinka circle 39%, Shinka cloudcast 86%. The other runs are between 4% and 22%.

## Train vs val

Only the final best was scored on val. Circle and Heilbronn use one instance, so train and val match. Gap means train score minus val score. The seed already has a gap because the splits differ.

| Task | Seed gap | SkyDiscover best gap | Shinka best gap |
|---|---:|---:|---:|
| signal | 0.003 | 0.003 | 0.008 |
| prism | 0.561 | 1.249 | 0.532 |

Signal SkyDiscover matches the seed's gap. Shinka's signal gap is a bit larger. Prism SkyDiscover's gap is about twice the seed's: train went up by 1.32, val only by 0.63. Prism Shinka's gap matches the seed, and the val gain (+4.46) matches the train gain (+4.43). Cloudcast Shinka's score is the zero-cost hack, so its train/val gap is not useful.
