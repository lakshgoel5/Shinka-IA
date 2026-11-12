# Five experiment stats

Numbers below are computed from `outputs/shinka/5 experiments/extracted`. Each run folder stores the train-best program (`best_program.py`, `best_program_info.json`) and two evaluations of that program: train (`metrics.json` or `train_metrics.json`) and val (`val.json`). All 25 val rescores finished with `n_failed = 0` and `n_timeout = 0`. The two `val_rerun.json` files (circle `parameter_tuning`, circle `tie_aware`) match `val.json`.

The budget column is the context-limited Shinka run in `failure_modes.md` (the baseline these five runs share). Seed val is from `5_exps.md`. The search-dynamics section uses each run's `programs.sqlite`: `latest_runs` for `diverse_init`, `forcing_rewrite`, and `evaluator_diagnosis`, the zips in `outputs/shinka/5 experiments` for `parameter_tuning` and `tie_aware`, and `outputs/shinka/<task>_budget` for the budget runs. A draw that never became a stored program is not in these databases, so the parse-failure counts in `analysis.md` (unclosed fence, empty reply, missed `SEARCH` block) are not repeated here.

Higher is better on every task. Cloudcast score is `1 / (1 + cost)`. Prism score is `1 / max KVPR`. Signal score is `1 / (1 + penalty)`.

Definitions:

- **Correct rate.** `n_correct / n_programs` from `best_program_info.json`. This is the share of stored programs the evaluator marked correct, including the seed. On `diverse_init`, prism has 506 stored rows and signal 508, because unevaluated island copies are stored with the 500 evaluations.
- **Best generation.** `generation` of the stored train-best. Generation 0 is the seed. The budget is 500 evaluations.
- **After best.** `(500 − generation) / 500`. Share of the evaluation budget that comes after the stored best.
- **Gap.** Train score minus val score of that same program.

Circle and Heilbronn are one instance. A gap there is a second run of the same instance. Cloudcast, prism, and signal use a held-out split (train 5 / 50 / 5 instances, val 20 / 100 / 20).

## Validation score of the train-best

| Task | Seed | Budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| circle_packing_rect | 0 | 0.9379 | **0.9984** | 0.9980 | 0.9898 | 0.9922 | 0.9739 |
| cloudcast | 0.0095 | 0.0111 | 0.01159 | 0.01154 | 0.01159 | **0.01211** | 0.01159 |
| heilbronn_triangle | 0 | 0.7015 | 0.6850 | 0.8438 | 0.7819 | 0.8300 | **0.8831** |
| prism | 21.1879 | 25.3971 | 25.3584 | 40.6485\* | 25.3018 | 25.6143 | **25.6653** |
| signal_processing | 0.5078 | 0.6839 | 0.6864 | 0.7096 | **0.7099** | 0.6106 | 0.6630 |

\*Prism `forcing_rewrite` is the `genetic_model_placement` program that indexes GPUs with `range(len(models))` instead of `range(gpu_num)`. The evaluator did not reject `gpu_id >= gpu_num`, so both splits are inflated. Its honest comparison point is missing from this extract. Among the other four prism runs, `evaluator_diagnosis` is highest on val.

`diverse_init`, `parameter_tuning`, and `evaluator_diagnosis` land on the same cloudcast cost vector: train `0.00902093` and val `0.01158887` match exactly, from three different programs (16,971, 17,802, and 9,474 characters).

Val minus budget:

| Task | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|
| circle | +0.0605 | +0.0601 | +0.0519 | +0.0543 | +0.0360 |
| cloudcast | +0.00049 | +0.00044 | +0.00049 | +0.00101 | +0.00049 |
| heilbronn | −0.0165 | +0.1423 | +0.0804 | +0.1285 | +0.1816 |
| prism | −0.0387 | +15.2514\* | −0.0953 | +0.2172 | +0.2682 |
| signal | +0.0025 | +0.0257 | +0.0260 | −0.0733 | −0.0209 |

Every circle run beats the budget. Cloudcast moves by about `0.0004` to `0.0010`. Heilbronn `diverse_init` is the only Heilbronn run under the budget, and that number is the rescore (see the gap section): its stored train score is `0.8302`. Signal `tie_aware` and `evaluator_diagnosis` finish under the budget. Prism `parameter_tuning` and `diverse_init` finish under the budget by `0.10` and `0.04`.

## Train score of the same program

| Task | Budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 0.9379 | 0.9984 | 0.9993 | **1.0000** | 0.9942 | **1.0000** |
| cloudcast | 0.00813 | **0.009021** | 0.008998 | **0.009021** | 0.008782 | **0.009021** |
| heilbronn | 0.7015 | 0.8302 | 0.8499 | 0.7819 | 0.8300 | **0.8831** |
| prism | 25.7159 | 25.9639 | 40.6981\* | 25.8159 | 26.1545 | **26.1729** |
| signal | 0.7034 | 0.7081 | 0.7077 | **0.7351** | 0.6115 | 0.6690 |

Circle train and val pick different winners. `parameter_tuning` and `evaluator_diagnosis` both print as train `1.0000` (`0.99999976` and `0.99999966`). Their val rescores are `0.9898` and `0.9739`. The val winner is `diverse_init` at `0.9984`, whose train and val match.

Cloudcast train and val also disagree across runs. The three tied programs have the best train score (`0.009021`) and a middle val score. `tie_aware` has the worst train score (`0.008782`) and the best val score (`0.01211`).

Heilbronn, prism (aside from the GPU-index program), and signal pick the same winner on train and on val: `evaluator_diagnosis`, `evaluator_diagnosis`, and `parameter_tuning`.

## Gap (train − val)

| Task | Seed gap | Budget gap | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| circle | 0 | 0 | 0.0000 | 0.0013 | 0.0102 | 0.0019 | 0.0261 |
| cloudcast | — | −0.0030 | −0.00257 | −0.00254 | −0.00257 | −0.00333 | −0.00257 |
| heilbronn | 0 | 0 | 0.1452 | 0.0062 | 0.0000 | 0.0000 | 0.0000 |
| prism | 0.561 | 0.319 | 0.606 | 0.050\* | 0.514 | 0.540 | 0.508 |
| signal | 0.003 | 0.020 | 0.0217 | −0.0019 | 0.0252 | 0.0008 | 0.0061 |

Seed gaps are from `analysis.md` (prism `0.561`, signal `0.003`). Circle and Heilbronn seeds have gap 0 because the instance is the same.

On circle, six of the ten single-instance rescores stay within `0.007` of the stored train score. The three that move are `evaluator_diagnosis` circle (`1.0000` → `0.9739`), `parameter_tuning` circle (`1.0000` → `0.9898`), and `diverse_init` Heilbronn (`0.8302` → `0.6850`). The Heilbronn program sets `np.random.seed(42)` and then runs a fixed genetic algorithm (`POPULATION_SIZE = 50`, `NUM_GENERATIONS = 150`) plus 500 steps of local search. The rescore still came back `0.145` lower. `diverse_init` circle is the stable high score: train and val differ by `1e-9`. Its val log is only an `OptimizeWarning` for an unknown `gtol` option.

Cloudcast’s gap is negative on every run, including the three programs with identical instance scores. The 20 val configs score higher than the 5 train configs under the same routing. `tie_aware`’s gap is the most negative because its train mean dropped and its val mean rose.

Honest prism gaps sit between `0.508` and `0.606`, around the seed gap `0.561` and above the budget gap `0.319`. `evaluator_diagnosis` has the smallest honest gap and the highest honest val. The GPU-index program’s gap is `0.050` because both splits moved up together: train instance scores run from `29.44` to `59.63` (mean `40.70`), while the honest runs bottom out at `16.46`.

Signal `parameter_tuning` has the largest signal gap (`0.0252`), just above the budget gap (`0.020`). `forcing_rewrite` val (`0.7096`) is within `0.0003` of that best val, with train below val.

## Correct rate and when the best arrives

Correct rate, then best generation and the share of the 500 evaluations that come after it.

| Task | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|
| circle | 414/501 = 0.826 | 364/502 = 0.725 | 381/502 = 0.759 | 461/502 = 0.918 | 311/502 = 0.620 |
| cloudcast | 435/501 = 0.868 | 385/502 = 0.767 | 466/502 = 0.928 | 474/502 = 0.944 | 454/502 = 0.904 |
| heilbronn | 469/501 = 0.936 | 428/502 = 0.853 | 470/502 = 0.936 | 439/502 = 0.875 | 467/502 = 0.930 |
| prism | 444/506 = 0.877 | 386/502 = 0.769 | 474/502 = 0.944 | 463/502 = 0.922 | 466/502 = 0.928 |
| signal | 430/508 = 0.846 | 304/502 = 0.606 | 438/502 = 0.873 | 459/502 = 0.914 | 424/502 = 0.845 |

Unweighted mean of the five task rates: `tie_aware` 0.915, `parameter_tuning` 0.888, `diverse_init` 0.871, `evaluator_diagnosis` 0.845, `forcing_rewrite` 0.744. `forcing_rewrite` is the lowest correct rate on every task. The two lowest cells are `forcing_rewrite` signal (`198` incorrect) and `evaluator_diagnosis` circle (`191` incorrect). `tie_aware` circle is `41` incorrect, against `191` on `evaluator_diagnosis` circle.

| Task | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|
| circle | 400 (20%) | 487 (3%) | 369 (26%) | 244 (51%) | 476 (5%) |
| cloudcast | 230 (54%) | 374 (25%) | 316 (37%) | 300 (40%) | 28 (94%) |
| heilbronn | 479 (4%) | 434 (13%) | 468 (6%) | 418 (16%) | 397 (21%) |
| prism | 386 (23%) | 134 (73%)\* | 496 (1%) | 378 (24%) | 230 (54%) |
| signal | 440 (12%) | 260 (48%) | 488 (2%) | 441 (12%) | 479 (4%) |

The cell is `generation (share of evaluations after that generation)`.

Two runs place the stored best before 30% of the budget, which is the early-stop cut used in `failure_modes.md`:

- `evaluator_diagnosis` cloudcast, generation 28. 472 of 500 evaluations come after it, and the program is the shared cloudcast plateau (`0.01159` val).
- `forcing_rewrite` prism, generation 134. That is the GPU-index program. 366 evaluations come after it and do not beat it.

`tie_aware` circle is the earliest circle best (generation 244, 51% of the budget after it) and still the third-best circle val. `parameter_tuning` prism is the latest best in the set (generation 496) and the lowest honest prism val. `parameter_tuning` signal and circle, and `evaluator_diagnosis` circle, Heilbronn, and signal, are still setting the stored best in the last 10% of the budget.

## Spread across instances

Population spread and parent counts are not in this extract. What is here is the spread of the selected program across instances.

### Signal, by class

Mean score. Train is one instance of each class. Val is four.

| Experiment | Split | sinusoid+trend | multi-frequency | chirp | steps | random walk |
|---|---|---:|---:|---:|---:|---:|
| diverse_init | train | 0.752 | 0.729 | 0.557 | 0.740 | 0.762 |
| diverse_init | val | 0.753 | 0.722 | 0.511 | 0.705 | 0.741 |
| forcing_rewrite | train | 0.727 | 0.634 | 0.623 | 0.785 | 0.769 |
| forcing_rewrite | val | 0.721 | 0.646 | 0.627 | 0.774 | 0.779 |
| parameter_tuning | train | 0.845 | 0.723 | 0.621 | 0.719 | 0.768 |
| parameter_tuning | val | 0.854 | 0.720 | 0.536 | 0.708 | 0.731 |
| tie_aware | train | 0.730 | 0.599 | 0.514 | 0.604 | 0.611 |
| tie_aware | val | 0.725 | 0.597 | 0.509 | 0.602 | 0.620 |
| evaluator_diagnosis | train | 0.829 | 0.669 | 0.630 | 0.601 | 0.617 |
| evaluator_diagnosis | val | 0.825 | 0.661 | 0.615 | 0.597 | 0.617 |

Chirp is the weak class on every run. The `parameter_tuning` gap is mostly chirp (`0.621` → `0.536`) and random walk (`0.768` → `0.731`). Its sinusoid val is higher than its sinusoid train (`0.854` vs `0.845`). `forcing_rewrite` holds chirp (`0.623` → `0.627`) and is `0.0003` below `parameter_tuning` on the overall val mean. `evaluator_diagnosis` also holds chirp (`0.630` → `0.615`) and has overall gap `0.006`, with a lower level. `tie_aware` is flat across the split and low on every class, chirp `0.51`.

Every signal best calls `savgol_filter`. `diverse_init`, `forcing_rewrite`, and `parameter_tuning` also call `filtfilt`. Those three are the three highest signal val scores. A centered smoother uses future samples, so these scores are the same kind of non-causal number flagged for the budget run.

### Cloudcast, by config

Train is one config per group. Val is the mean of four. Score is `1 / (1 + cost)`.

| Experiment | Split | intra_aws | intra_azure | intra_gcp | inter_agz | inter_gaz2 |
|---|---|---:|---:|---:|---:|---:|
| shared plateau | train | 0.017232 | 0.009999 | 0.006249 | 0.005812 | 0.005812 |
| shared plateau | val | 0.021262 | 0.013607 | 0.008529 | 0.007734 | 0.006813 |
| forcing_rewrite | train | 0.017232 | 0.009999 | 0.006134 | 0.005812 | 0.005812 |
| forcing_rewrite | val | 0.021262 | 0.013607 | 0.008481 | 0.007535 | 0.006813 |
| tie_aware | train | 0.017232 | 0.009999 | 0.006756 | 0.004660 | 0.005263 |
| tie_aware | val | 0.021265 | 0.013698 | 0.009767 | 0.007995 | 0.007847 |

The shared plateau is `diverse_init`, `parameter_tuning`, and `evaluator_diagnosis`. `forcing_rewrite` matches it on four of five train configs and is worse on `intra_gcp`. `tie_aware` matches `intra_aws` and `intra_azure` on train, is worse on both inter configs on train, and is better on all five groups on val. The val gain is largest on `intra_gcp` (`0.00853` → `0.00977`), `inter_agz` (`0.00773` → `0.00800`), and `inter_gaz2` (`0.00681` → `0.00785`).

### Prism instance spread

Honest runs. Train is 50 instances, val is 100.

| Experiment | Train min | Train std | Val min | Val std | Val mean |
|---|---:|---:|---:|---:|---:|
| diverse_init | 16.46 | 5.16 | 14.40 | 4.94 | 25.3584 |
| parameter_tuning | 16.46 | 5.10 | 16.47 | 4.84 | 25.3018 |
| tie_aware | 16.46 | 5.09 | 16.47 | 4.89 | 25.6143 |
| evaluator_diagnosis | 16.46 | 5.08 | 17.75 | 4.85 | 25.6653 |
| forcing_rewrite\* | 29.44 | 8.02 | 28.33 | 6.69 | 40.6485 |

The four honest programs share the same worst training instance (`16.46`) and the same best training instance (`42.875` on `diverse_init`, `evaluator_diagnosis`, and `tie_aware`). Val standard deviation stays near `4.9`. About 54 to 59 of the 100 val instances fall below that run’s train mean. The GPU-index program shifts the whole distribution, including the minimum.

## Selected program

| Task | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|
| circle | 18,710 (479) | 17,585 (441) | 31,025 (795) | 12,185 (332) | 11,143 (309) |
| cloudcast | 16,971 (384) | 10,795 (303) | 17,802 (399) | 12,830 (344) | 9,474 (265) |
| heilbronn | 11,003 (284) | 12,030 (322) | 13,918 (375) | 6,464 (181) | 12,729 (389) |
| prism | 13,613 (287) | 16,289 (372) | 12,553 (327) | 17,960 (395) | 10,701 (271) |
| signal | 9,794 (272) | 11,208 (329) | 9,089 (241) | 14,053 (385) | 13,466 (326) |

The cell is characters, then lines. `parameter_tuning` circle is the longest program in the set (31,025 characters). `tie_aware` Heilbronn is the shortest (6,464).

`# FAMILY:` is present only on the `forcing_rewrite` bests, which is the run that asks for it:

| Task | Family tag |
|---|---|
| circle | `grasp_slsqp_packing` |
| cloudcast | `optimized_relay_multicast` |
| heilbronn | `genetic_algorithm_for_point_placement` |
| prism | `genetic_model_placement` |
| signal | `adaptive_savgol_fir_huber_streamlined` |

## Search dynamics

Same definitions as `analysis.md`, checked on the original circle baseline (`outputs/shinka/circle_packing_rect_baseline`): null-delta 13/500, exact repeat 35/500, last new best at generation 390, 94% of the gain in the first 20%, top-10 standard deviation 0.013 → 0.010, busiest parent 6 children.

An evaluated program is a stored row that is not the seed and not an unevaluated island copy. `parameter_tuning` has 499 of these. The other runs have 500. A new record is a correct score strictly above the best correct score so far. Two scores count as tied when their absolute gap is at most `1e-6` times the larger of 1 and the two absolute values, which is the rule in the tie-aware sampler.

### Copies

Null-delta means the evaluated code is identical to its parent. Exact repeat means the code is identical to any program already stored, including the parent.

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 9/500 | 7/500 | 1/500 | 4/499 | 5/500 | 1/500 |
| cloudcast | 3/500 | 4/500 | 4/500 | 6/499 | 2/500 | 7/500 |
| heilbronn | 2/500 | 9/500 | 0/500 | 0/499 | 2/500 | 4/500 |
| prism | 9/500 | 1/500 | 4/500 | 16/499 | 3/500 | 3/500 |
| signal | 1/500 | 3/500 | 0/500 | 0/499 | 2/500 | 2/500 |

Exact repeats:

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 11/500 | 8/500 | 1/500 | 5/499 | 21/500 | 15/500 |
| cloudcast | 5/500 | 5/500 | 4/500 | 10/499 | 8/500 | 8/500 |
| heilbronn | 10/500 | 16/500 | 0/500 | 11/499 | 7/500 | 12/500 |
| prism | 9/500 | 20/500 | 4/500 | 25/499 | 5/500 | 5/500 |
| signal | 10/500 | 14/500 | 0/500 | 7/499 | 5/500 | 8/500 |

Every exact-repeat rate is at or below the original circle baseline (35/500). The high cells are `tie_aware` circle (21/500), `diverse_init` prism (20/500), and `parameter_tuning` prism (25/499 exact, 16 of them null-deltas). The tuner log contains probes with `z = 0` that resubmit the parent's constants, which is a null-delta by construction. `forcing_rewrite` Heilbronn and signal stored no copy of an earlier program.

### How much of the gain arrives early

Share of `(final train best − seed)` already achieved by the best correct score in the first 20% of evaluated programs, then the first 50%. A printed 100% means less than half a percent of the gain was still ahead. Seed train scores are circle 0, cloudcast 0.00526, Heilbronn 0, prism 21.749, signal 0.511.

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 85% / 95% | 99% / 100% | 100% / 100% | 100% / 100% | 89% / 100% | 100% / 100% |
| cloudcast | 16% / 98% | 81% / 100% | 93% / 94% | 99% / 100% | 94% / 98% | 100% / 100% |
| heilbronn | 96% / 100% | 94% / 98% | 74% / 81% | 75% / 95% | 55% / 95% | 73% / 90% |
| prism | 74% / 98% | 93% / 94% | 23% / 100% | 94% / 99% | 99% / 100% | 100% / 100% |
| signal | 48% / 81% | 44% / 97% | 79% / 88% | 31% / 56% | 0% / 82% | 28% / 81% |

Circle's late generations move the score by less than 0.003 once it is already above 0.990. `evaluator_diagnosis` cloudcast has its whole gain by generation 28. `tie_aware` signal is still at the seed after 20% of the run, and at generation 100 the best is still 0.511. `parameter_tuning` signal has only 56% of its gain at the halfway mark. The final 0.735 is at generation 488.

New records after generation 100:

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 4 | 5 | 3 | 2 | 9 | 2 |
| cloudcast | 5 | 3 | 3 | 1 | 4 | 0 |
| heilbronn | 1 | 5 | 10 | 5 | 6 | 8 |
| prism | 6 | 5 | 1 | 9 | 4 | 3 |
| signal | 11 | 11 | 4 | 8 | 14 | 10 |

`forcing_rewrite` Heilbronn is the late-record run: 10 new records after generation 100, against 1 on the budget run. Its train score goes 0.632 at generation 100, 0.685 at 200, 0.713 at 350, 0.850 at the end. `tie_aware` signal has 14 records after generation 100 and still finishes at 0.611, under the budget's 0.703. Prism `forcing_rewrite` has one record after generation 100, the jump to 40.70.

### Top 10 scores

Sample standard deviation of the 10 highest correct scores, at the first quarter of the evaluated programs and at the end. A 0 means those 10 scores are the same number.

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 0.010 → 0.016 | 0.049 → 0.000 | 0.003 → 0.001 | 0.001 → 0.000 | 0.007 → 0 | 0.004 → 0 |
| cloudcast | 0 → 0 | 0.001 → 0 | 0.001 → 0 | 0 → 0 | 0.001 → 0 | 0 → 0 |
| heilbronn | 0.060 → 0.016 | 0.013 → 0.000 | 0.029 → 0.021 | 0.044 → 0.005 | 0.126 → 0.013 | 0.051 → 0 |
| prism | 0.011 → 0.025 | 0.375 → 0.058 | 0.123 → 4.59 | 0.076 → 0.022 | 0.028 → 0.011 | 0.007 → 0.002 |
| signal | 0.002 → 0.001 | 0.003 → 0.000 | 0.010 → 0.007 | 0.025 → 0.004 | 0.025 → 0.002 | 0.018 → 0.009 |

The count of distinct correct scores still goes up. Circle `tie_aware` goes from 73 scores in the first quarter to 283 at the end, while its top 10 become one score. Cloudcast's top 10 is one score at the end of every run. Prism `forcing_rewrite` widens to 4.59 because the top 10 mixes the 40.7 GPU-index score with honest scores near 26. Heilbronn `forcing_rewrite` is the run whose top 10 stays spread out (0.021) while the record is still moving.

### Parents

Children of the single most-used parent, and the share of evaluated children whose parent was tied for the best score among earlier generations.

| Task | budget | diverse_init | forcing_rewrite | parameter_tuning | tie_aware | evaluator_diagnosis |
|---|---:|---:|---:|---:|---:|---:|
| circle | 7 (18%) | 24 (30%) | 16 (22%) | 9 (40%) | 26 (7%) | 15 (48%) |
| cloudcast | 9 (18%) | 24 (41%) | 10 (29%) | 11 (52%) | 19 (24%) | 7 (90%) |
| heilbronn | 13 (5%) | 24 (15%) | 11 (9%) | 13 (24%) | 18 (8%) | 8 (14%) |
| prism | 9 (9%) | 24 (7%) | 12 (4%) | 11 (9%) | 16 (7%) | 14 (16%) |
| signal | 8 (18%) | 28 (20%) | 13 (9%) | 11 (13%) | 15 (11%) | 13 (14%) |

The busiest parent has 7 to 28 children, out of 500. `diverse_init` is the run that reuses one parent the most, at 24 to 28 children, and that parent still has only 5–6% of the children.

The tied-parent share is the large number. `evaluator_diagnosis` cloudcast is 448/500 (90%): the best score is set at generation 28, and later parents are that plateau. `parameter_tuning` cloudcast is 261/499 (52%) and circle is 201/499 (40%). `tie_aware` is the lowest tied-parent share on circle (36/500) and Heilbronn (39/500).

The tie-aware sampler log is a different count: it records the parent draw, including draws that never became a stored program, and it flags a draw whose chosen parent sat in a tie for the top score. That log is what `5_exps.md` quotes.

| Task | Draws | From a tied top | From the current top score |
|---|---:|---:|---:|
| circle | 556 | 22 (4.0%) | 68 (12%) |
| cloudcast | 512 | 117 (23%) | 182 (36%) |
| heilbronn | 503 | 20 (4.0%) | 74 (15%) |
| prism | 531 | 9 (1.7%) | 73 (14%) |
| signal | 526 | 9 (1.7%) | 84 (16%) |

Four tasks are under 5% tied-top draws. Cloudcast is 23%. The sampler removed no code duplicates on four tasks and 8 on signal.

### Operators

Correct evaluations over all evaluations of that patch type. `cross` is 3–15% of evaluations. `family_rewrite` is about 15% on that experiment. `param_tune` is the numeric tuner.

| Task | Run | diff | full | cross |
|---|---|---:|---:|---:|
| circle | budget | 310/353 = 0.88 | 99/136 = 0.73 | 10/11 = 0.91 |
| circle | diverse_init | 279/329 = 0.85 | 120/157 = 0.76 | 14/14 = 1.00 |
| circle | forcing_rewrite | 226/301 = 0.75 | 78/107 = 0.73 | 12/13 = 0.92 |
| circle | parameter_tuning | 236/324 = 0.73 | 89/122 = 0.73 | 13/13 = 1.00 |
| circle | tie_aware | 264/281 = 0.94 | 134/145 = 0.92 | 61/74 = 0.82 |
| circle | evaluator_diagnosis | 179/289 = 0.62 | 84/157 = 0.54 | 46/54 = 0.85 |
| cloudcast | budget | 240/313 = 0.77 | 101/154 = 0.66 | 29/33 = 0.88 |
| cloudcast | diverse_init | 274/311 = 0.88 | 148/176 = 0.84 | 12/13 = 0.92 |
| cloudcast | forcing_rewrite | 241/288 = 0.84 | 71/98 = 0.72 | 26/27 = 0.96 |
| cloudcast | parameter_tuning | 309/325 = 0.95 | 125/143 = 0.87 | 23/25 = 0.92 |
| cloudcast | tie_aware | 290/305 = 0.95 | 139/150 = 0.93 | 43/45 = 0.96 |
| cloudcast | evaluator_diagnosis | 277/306 = 0.91 | 139/157 = 0.89 | 36/37 = 0.97 |
| heilbronn | budget | 277/303 = 0.91 | 141/151 = 0.93 | 46/46 = 1.00 |
| heilbronn | diverse_init | 294/302 = 0.97 | 132/155 = 0.85 | 42/43 = 0.98 |
| heilbronn | forcing_rewrite | 214/242 = 0.88 | 108/137 = 0.79 | 31/34 = 0.91 |
| heilbronn | parameter_tuning | 260/275 = 0.95 | 135/144 = 0.94 | 39/40 = 0.97 |
| heilbronn | tie_aware | 261/302 = 0.86 | 127/147 = 0.86 | 49/51 = 0.96 |
| heilbronn | evaluator_diagnosis | 266/287 = 0.93 | 133/145 = 0.92 | 66/68 = 0.97 |
| prism | budget | 304/330 = 0.92 | 121/144 = 0.84 | 26/26 = 1.00 |
| prism | diverse_init | 272/293 = 0.93 | 128/168 = 0.76 | 38/39 = 0.97 |
| prism | forcing_rewrite | 247/280 = 0.88 | 92/127 = 0.72 | 12/17 = 0.71 |
| prism | parameter_tuning | 280/289 = 0.97 | 104/123 = 0.85 | 47/47 = 1.00 |
| prism | tie_aware | 284/310 = 0.92 | 138/150 = 0.92 | 39/40 = 0.97 |
| prism | evaluator_diagnosis | 280/294 = 0.95 | 129/148 = 0.87 | 55/58 = 0.95 |
| signal | budget | 273/297 = 0.92 | 57/152 = 0.38 | 43/51 = 0.84 |
| signal | diverse_init | 274/293 = 0.94 | 108/164 = 0.66 | 40/43 = 0.93 |
| signal | forcing_rewrite | 226/250 = 0.90 | 43/133 = 0.32 | 33/46 = 0.72 |
| signal | parameter_tuning | 276/295 = 0.94 | 84/126 = 0.67 | 35/38 = 0.92 |
| signal | tie_aware | 265/287 = 0.92 | 141/162 = 0.87 | 51/51 = 1.00 |
| signal | evaluator_diagnosis | 266/314 = 0.85 | 116/144 = 0.81 | 40/42 = 0.95 |

`diff` is above 0.84 on every run except circle `forcing_rewrite` (0.75), circle `parameter_tuning` (0.73), and circle `evaluator_diagnosis` (0.62). `full` is the weak operator on signal: 0.38 on the budget run and 0.32 under `forcing_rewrite`. `cross` is the smallest bucket and is at 0.82 or better except signal `forcing_rewrite` (0.72) and prism `forcing_rewrite` (0.71).

On the added operators:

| Task | family_rewrite | param_tune |
|---|---:|---:|
| circle | 46/79 = 0.58 | 40/40 = 1.00 |
| cloudcast | 45/87 = 0.52 | 6/6 = 1.00 |
| heilbronn | 73/87 = 0.84 | 33/40 = 0.82 |
| prism | 33/76 = 0.43 | 40/40 = 1.00 |
| signal | 0/71 = 0.00 | 40/40 = 1.00 |

Where one operator's best correct score is strictly above the others, it is `diff`, with three exceptions. Prism budget and prism `diverse_init` are led by `full` (25.716 and 25.964). Signal `parameter_tuning` is led by `full` (0.735), above `diff` at 0.728 and `param_tune` at 0.670. Prism `forcing_rewrite` is led by `family_rewrite` at 40.70, which is the GPU-index program. The best honest score in that same run is 26.180, reached by both `diff` and `cross`.

`family_rewrite` never holds the best honest score. Its best correct program is below `diff` on circle (0.941 vs 0.999), cloudcast (0.00877 vs 0.00900), Heilbronn (0.637 vs 0.850), and signal (no correct program). Every `family_rewrite` call changed the family name: 79/79, 87/87, 87/87, 76/76, and 71/71. The runs named 124, 156, 172, 117, and 152 distinct families.

### What each experiment log adds

**diverse_init.** The pre-pass is 8 families, 3 attempts each.

| Task | Families with a correct program | Correct attempts | Best pre-pass score | Best at generation 100 | Seed copies |
|---|---:|---:|---:|---:|---:|
| circle | 8/8 | 18/24 | 0.846 | 0.991 | 0 |
| cloudcast | 8/8 | 18/24 | 0.00526 | 0.00832 | 0 |
| heilbronn | 8/8 | 20/24 | 0.572 | 0.780 | 0 |
| prism | 3/8 | 3/24 | 22.28 | 25.68 | 5 |
| signal | 0/8 | 0/24 | — | 0.597 | 7 |

Cloudcast's pre-pass best equals the seed. The correct cloudcast programs in the pre-pass did not raise the score. Signal produced no correct program in 24 attempts, so 7 islands started from a copy of the seed. At the generation-100 halving, circle kept island 5 (`constraint_propagation_and_backtracking`, best 0.991) and Heilbronn kept island 1 (`genetic_algorithm`, best 0.780). Both were still the leading island at generation 200.

**parameter_tuning.** Logged tuner evaluations, and how many of them beat the program they were tuned from.

| Task | Tuner evals | Beat the base program | Set a new record | Largest gain |
|---|---:|---:|---:|---:|
| circle | 40 | 1 | 1 | +0.00067 |
| cloudcast | 6 | 0 | 0 | 0 |
| heilbronn | 40 | 0 | 0 | 0 |
| prism | 40 | 2 | 2 | +0.015 |
| signal | 40 | 8 | 6 | +0.010 |

Circle, Heilbronn, prism, and signal each spent 20 evaluations at generation 150 and 20 at generation 350. Cloudcast logged nothing at generation 150 and 6 evaluations at generation 350. Circle's only improvement is the generation-350 step that reaches train 1.0000. Signal's tuner sets records in the middle of the run, and a later `full` rewrite is the program that finishes at 0.735. Heilbronn's 40 tuner evaluations include 33 correct programs and no improvement on the base.

**forcing_rewrite.** Covered with the operator table. The Heilbronn run is the one that keeps producing records: 10 after generation 100, against 1 on the budget run. Signal's 71 forced rewrites are all incorrect.

**tie_aware.** Covered with the sampler table. Four tasks are at 1.7–4.0% tied-top draws. Cloudcast stays at 23%.

### Why evaluated programs were incorrect

These are stored programs the evaluator rejected. Parse failures that never became a row are not included.

| Task | Largest pile of incorrect programs |
|---|---|
| circle | `evaluator_diagnosis` 145 `ValueError`, `forcing_rewrite` 92 timeouts. Budget is 44 `ValueError` and 29 timeouts. |
| cloudcast | `ValueError` on every run. Budget has 112 of them. `forcing_rewrite` adds 30 `SyntaxError` and 37 `NameError`. |
| heilbronn | `ValueError`. `forcing_rewrite` has 54, `tie_aware` 32, budget 21. |
| prism | `ValueError` and `TypeError`. `forcing_rewrite` also has 30 `ModuleNotFoundError` and 21 timeouts. |
| signal | `NameError` and `TypeError`, from a `process_signal` signature the rewrite drops. `forcing_rewrite` has 151 `NameError` out of 198 incorrect programs. Budget has 65 `TypeError` and 52 `NameError`. `tie_aware` brings signal failures down to 43. |

## Reading

Val above the budget baseline: all five circle runs, all five cloudcast runs, four Heilbronn runs, two honest prism runs (`evaluator_diagnosis`, `tie_aware`), and three signal runs (`parameter_tuning`, `forcing_rewrite`, `diverse_init`). The largest lifts are circle (about `+0.04` to `+0.06` over `0.9379`) and Heilbronn `evaluator_diagnosis` (`+0.182` over `0.7015`).

The train-best is a weak proxy for the val-best on circle and on cloudcast. Circle's train `1.0000` programs lose `0.010` and `0.026` on a rescore of the same instance. Cloudcast's best val program has the worst train score of the five.

`forcing_rewrite` has the lowest correct rate (mean 0.744, signal 0.606). On Heilbronn it is the run that keeps setting records after generation 100, and its val score is 0.8438. On signal, 71 `family_rewrite` calls produced no correct program, and 151 incorrect programs are a `NameError`. On prism the stored best is the GPU-index program from generation 134.

`tie_aware` has the highest correct rate (mean 0.915) and the best cloudcast val. Tied-top parent draws fall to 4.0%, 4.0%, 1.7%, and 1.7% on circle, Heilbronn, prism, and signal. Cloudcast stays at 23%. On signal the val score is 0.6106, and the first 20% of the run never leaves the seed.

`evaluator_diagnosis` cloudcast sets its best at generation 28, and 90% of later children are taken from a parent tied for that score. On Heilbronn and prism it is the best honest val. On circle the correct rate is 0.620, with 145 `ValueError`s, and the train `1.0000` rescores to 0.9739.

`diverse_init` is the circle val winner, and all 8 circle families were correct in the pre-pass. Signal's pre-pass was 0/24, and prism's was 3/24. `parameter_tuning` moves signal and, by 0.00067, circle. It does not move Heilbronn or cloudcast.
