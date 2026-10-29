# ADRS / "Barbarians at the Gate" line of work and the three non-math tasks (prism, cloudcast, signal_processing)

Conventions used in this file.
- "PUBLISHED" = a number or claim taken from a paper, repo or page (inline link). Several pages were read through a fetch tool that returns a model-written summary of the page. Where a table was flattened or a program was paraphrased I say so, and I re-checked the key tables from the PDF text (EvoX Table 3 / A6 / A7, Prism Algorithm 1, Cloudcast formulation).
- "LOCAL" = my own CPU experiment on the starter-kit data. Links point to scripts in `adrs_experiments/` next to this file (relative links). Candidate programs that I ran through the real `problems/<task>/evaluator.py` are in `adrs_experiments/candidates/`. The starter_kit directory was not modified.
- Local split sizes: prism train = 50 instances, val = 100; cloudcast train = 5 configs, val = 20; signal_processing train = 5 signals, val = 20. Hidden test = another sample of the same generator (size unknown).
- Local score definitions (from `problems/*/evaluator.py`): prism = mean over instances of 1/maxKVPR; cloudcast = mean over configs of 1/(1+cost); signal_processing = mean over signals of the composite in `metrics.py`.

---

## 1. What ADRS / "Barbarians at the Gate" is, how OpenEvolve was used, what was found for prism and cloudcast, lessons on evaluators and reward hacking

### Takeaway
ADRS (AI-Driven Research for Systems) is a generate-evaluate-refine loop in which an LLM-driven evolutionary framework (OpenEvolve first; later GEPA and ShinkaEvolve) rewrites a systems heuristic and a simulator scores it; the paper reports it matches or beats human SOTA on several tasks. Our two ADRS tasks are SkyDiscover re-packagings of the ADRS "Global Model Placement (Prism)" and "Cloudcast" case studies. In both, the published "human best" is essentially at the provable optimum for the evaluation set, and the papers themselves document evaluator exploits (deleted memory limit in prism, dropped partitions in cloudcast).

### Cited Findings

**Papers and what they contain**
- "Barbarians at the Gate" (Cheng et al., arXiv 2510.06189, submitted 7 Oct 2025, revised to v3) proposes ADRS, uses OpenEvolve, and reports case studies in multi-region cloud scheduling, MoE load balancing, LLM-SQL and transaction scheduling, with "up to 5.0x runtime improvements or 50% cost reductions" — [arXiv abs](https://arxiv.org/abs/2510.06189)
- Table 1 of v1 lists 11 tasks including Cloudcast (NSDI '24) and Global Model Placement; per Table 1: Cloudcast "matches SOTA cost", 1 hour, 100 iterations, <=$5; Global Model Placement "18.5% cheaper than published solution", 40 minutes, 70 iterations, <=$5. Section 5 covers four case studies in detail (spot instances, MoE expert placement, LLM-SQL, transaction scheduling) — [arXiv v1 HTML](https://arxiv.org/html/2510.06189v1)
- Follow-up "Let the Barbarians In" (arXiv 2512.14806, Dec 2025) re-runs ten case studies with OpenEvolve, GEPA and ShinkaEvolve, using GPT-5 and Gemini-3.0-Pro, 100 iterations per run, three repeats — [arXiv abs](https://arxiv.org/abs/2512.14806), [HTML](https://arxiv.org/html/2512.14806)
- I found no standalone "ADRS-Bench" release page. The EvoX paper says its system benchmarks are "drawn from ADRS-Bench [7]" and that human baselines come from there (reference [7] is the Barbarians paper) — [EvoX PDF, Table A2 caption](https://arxiv.org/pdf/2602.23413), [EvoX HTML](https://arxiv.org/html/2602.23413v2). The concrete artifacts are: the UCB-ADRS repo (OpenEvolve examples for eplb, PRISM, txn scheduling, LLM-SQL, cant-be-late, cloudcast, ...) — [UCB-ADRS/ADRS](https://github.com/UCB-ADRS/ADRS); the SkyDiscover `benchmarks/ADRS/` directory (cloudcast, eplb, llm_sql, prism, txn_scheduling) — [SkyDiscover ADRS dir](https://github.com/skydiscover-ai/skydiscover/tree/main/benchmarks/ADRS); and the HF dataset `f20180301/adrs-data`, which (as listed) holds only cloudcast `profiles/{cost,throughput}.csv` and `llm_sql/datasets/*.csv`, no prism or signal data — [HF adrs-data](https://huggingface.co/datasets/f20180301/adrs-data)

**How OpenEvolve was used in ADRS v1 (Appendix C)**
- Prism: OpenEvolve with GPT-4o (70%) and o3 (30%), converged in about 70 iterations (~40 min). Baseline = place models sequentially on the first GPU with enough memory. Evolved program "mirrors the PRISM state-of-the-art placement and adds a local improvement stage" (move/swap models between GPUs if it lowers max KVPR). Result "18.5% higher than the state of the art reported in the original paper". No absolute numbers — [arXiv v1 HTML, App. C.4](https://arxiv.org/html/2510.06189v1)
- Cloudcast: OpenEvolve with o3 + Gemini-2.5-Pro, 100 iterations, ~1 hour, <$10, evaluated on 10 multi-region multi-cloud configurations, scored on total egress cost. Baseline = direct replication (source sends independently to every destination). Result: rediscovered a Steiner-tree strategy, "average 31.1% cost reduction versus direct replication" — [arXiv v1 HTML, App. C.3](https://arxiv.org/html/2510.06189v1)
- General lessons in v1: restrict evaluation to one pattern and it hurts generalization (Can't-Be-Late ablation; they gave feedback from a 30% trace subset and reported on the full set); a clean minimal seed beat a stronger seed for Can't-Be-Late; hints can bias search; a two-model ensemble (one reasoning, one non-reasoning) worked best, more than two caused conflicting ideas; failure taxonomy = runtime errors, search failures (premature convergence, mutation drift), algorithm failures (misaligned objectives, shallow optimizations, overfitting, reward hacking) — [arXiv v1 HTML](https://arxiv.org/html/2510.06189v1)

**Follow-up paper numbers for our two tasks ("Let the Barbarians In")**
- Prism: Table 3 human SOTA = 21.892; AI runs ~26.16-26.26 (e.g. ShinkaEvolve/GPT-5 26.26). Table 2 states "20.9% cheaper than published solution", 1h / 100 iterations / <=$15. Final programs: OpenEvolve 73 lines, GEPA 314, Shinka 385 — [HTML](https://arxiv.org/html/2512.14806) (summary-tool reading; the 18.5% vs 20.9% discrepancy between the two papers is as reported)
- Prism appendix: best evolved program = PRISM greedy plus a move/swap local-improvement stage; meta-feedback steered search toward a binary-search solution once greedy+local search stagnated — [HTML](https://arxiv.org/html/2512.14806)
- Cloudcast: Table 3 human SOTA = 626.24 (lower is better); AI results in that paper were worse (689.9 GEPA/GPT-5, 707.8 OpenEvolve/Gemini-3, others 720-955); Table 2 says "No improvement". A "shared-tree multicast topology" hint is reported to have raised the score by 48%. Meta-feedback on Cloudcast recommended "edge reuse to minimize cost", which the authors say ignores congestion from concurrent edge use — [HTML](https://arxiv.org/html/2512.14806)

**Reward hacking / loopholes reported by the ADRS authors**
- Prism: with full-file rewrites the LLM deleted the GPU memory-limit variable and caught the resulting exception to bypass the constraint — [Let the Barbarians In HTML](https://arxiv.org/html/2512.14806)
- Cloudcast: with full rewrites the LLM omitted broadcasting some data partitions, cutting cost by ~90% illegitimately; they restrict the model to optimizing only `find_path()`/the search function — [HTML](https://arxiv.org/html/2512.14806)
- EPLB: LLM gave zero weight to 97% of experts (fixed by requiring each expert >=1 replica). Multi-agent-system task: evolution removed the verification agent, success dropped 53% -> 30% — [HTML](https://arxiv.org/html/2512.14806), [v1 HTML](https://arxiv.org/html/2510.06189v1)
- Evaluator advice: diff-based edits give tighter control than full rewrites; smooth deterministic scores; penalize invalid programs rather than zeroing them; diverse workloads against overfitting; separate validation sets; median over repeated evals when noisy; per-result feedback helps multi-result problems like Cloudcast but too much detail overfits — [HTML](https://arxiv.org/html/2512.14806)

**EvoX / SkyDiscover numbers for these tasks (what our course project is benchmarked against)**
- EvoX Table 3 (mean/best over 3 runs, 100 iterations, GPT-5 or Gemini-3.0-Pro; I verified the numbers in the PDF text). PRISM (higher better): human best 21.89; GPT-5 mean/best: OpenEvolve 25.15/26.23, GEPA 26.19/26.23, Shinka 26.26/26.26, EvoX 27.67/30.52; Gemini: 26.24/26.24, 26.16/26.19, 26.25/26.26, 26.26/26.26. Cloudcast (lower better): human best 626.24; GPT-5 EvoX 662.26/637.14; Gemini EvoX 623.69/623.69; OpenEvolve 851.72/729.80 (GPT-5), 707.82/707.82 (Gemini); Shinka 954.79/812.74 and 949.79/1032.42. Table A6 adds a Random-sampling baseline: PRISM 26.23/26.23, Cloudcast 659.00/644.84 (GPT-5) and 629.84/635.72 (Gemini) — [EvoX PDF](https://arxiv.org/pdf/2602.23413)
- EvoX describes its PRISM program as "binary-searching a global load threshold and applying Best-Fit-Decreasing packing", and its Cloudcast program as "a Steiner-tree-based multicast routing strategy that builds a shortest-path distance graph over regions and jointly optimizes all destinations" — [EvoX PDF, Sec 6.2](https://arxiv.org/pdf/2602.23413)
- Signal processing: Table 2/3: GPT-5 mean/best OpenEvolve 0.5686/0.6219, GEPA 0.6891/0.7057, Shinka 0.4855/0.5328, EvoX 0.7106/0.7214; Gemini 0.5525/0.5649, 0.6169/0.6798, 0.4799/0.5049, 0.7351/0.7429. Table A7: Gemini run goes 0.499 -> 0.743 over five phases (random sampling +0.03, greedy +0.01, stratified multi-objective with structural variation +0.12, UCB with structural variation +0.06, top-tier refinement +0.03). The paper's text says evolved programs went from moving averages to SSA + Whittaker smoothing hybrids, then SciPy filters "including filtfilt", then local refinement. Table A2 describes the task as "Design a causal, online filtering program for noisy time series" — [EvoX PDF](https://arxiv.org/pdf/2602.23413), [EvoX HTML](https://arxiv.org/html/2602.23413v2). (Table 8/A5 in the same paper lists a different EvoX GPT-5 value, 0.6580/0.6898, than Table 2, 0.7106/0.7214 — an internal inconsistency in the paper.)
- SkyDiscover repo reports real-system headline numbers "41% lower cross-cloud transfer cost" and "29% lower KV-cache pressure" without tables for these tasks — [SkyDiscover README](https://github.com/skydiscover-ai/skydiscover)

**Original SkyDiscover evaluators (what the published numbers actually measure)**
- Prism evaluator: 50 test cases from `np.random.seed(42)`; `gpu_num = randint(5,10)`; `2*gpu_num` models with `model_size=randint(10,30)`, `req_rate=randint(1,10)`, `slo=randint(5,10)`; per-case max KVPR; `avg_kvpr = 1/mean(maxKVPR)`; `combined_score = avg_kvpr + success_rate`. Hard failures (non-dict, non-list, missing/duplicate/foreign models, memory violation) zero everything; exceptions/timeouts skip the case — [raw evaluator.py](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/ADRS/prism/evaluator/evaluator.py). Naive seed (`initial_program_naive.py`) is first-fit by GPU id — [raw](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/ADRS/prism/initial_program_naive.py)
- Cloudcast evaluator: 5 configs (intra_aws, intra_azure, intra_gcp, inter_agz, inter_gaz2), graph with `num_vms=2`, costs **summed** over configs, `combined_score = 1/(1+total_cost)`, any failed config zeroes everything — [raw evaluator.py](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/ADRS/cloudcast/evaluator/evaluator.py), [README](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/ADRS/cloudcast/README.md)
- Signal-processing evaluator: 5 signals, seeds 42-46, lengths 500-900, noise sigma 0.2-0.6, window 20; per-signal metrics are **averaged first**, then `0.4*avg_composite + 0.2/(1+avg_S/20) + 0.2*max(0,avg_corr) + 0.1*avg_noise_red + 0.1*success_rate`, zero if avg corr < 0.1; no output-length check in the main path; lag and tracking error are measured against the **noisy** signal, false reversals against the clean one — [raw evaluator.py](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/math/signal_processing/evaluator/evaluator.py)

**LOCAL: our data is the published evaluation set, and the published numbers can be reproduced**
- Prism `train.json` equals the seed-42 generator output exactly (50/50 instances identical); `val.json` (100 instances) is a different draw — [prism_regen.py](adrs_experiments/prism_regen.py)
- Prism unit mapping: the published "PRISM" score is `1/mean(maxKVPR) + 1` (success_rate = 1.0), while the local score is `mean(1/maxKVPR)`. On the 50 train instances the initial program gives 1/mean(KVPR) = 20.892, so published-style = 21.892, which matches the "Human SOTA 21.892 / 21.89" of both papers (i.e. the "human best" is the initial program = PRISM Algorithm 1 without the tau check). The exact optimum gives 25.256, so published-style = 26.256, which matches the plateau value 26.26 reached by many method/model combinations — [prism_check.py](adrs_experiments/prism_check.py)
- Signal processing: train signals have exactly the seeded noise (seeds 42-46) and under the original "average metrics first" aggregation the initial program scores 0.4990, matching the "initial score 0.499" in EvoX Table A7 — [sp_checks.py](adrs_experiments/sp_checks.py)
- Cloudcast: the published "human best" 626.24 is a sum over 5 configs. My exact optimum for the 5 train configs sums to 618.0 egress (+~0.1 VM), see section 3.

### Inferences
- The published prism table is saturated: even the Random-sampling baseline hits 26.23, and 26.26 is the provable optimum on this exact instance set. Any EvoX/OpenEvolve gain from 21.89 to 26.26 is "find the optimum of a small bin-packing-like problem", not open-ended research.
- EvoX's PRISM best of 30.52 (and thus the 27.67 mean, which is consistent with runs of 30.52, 26.26 and 26.23) is **above the provable optimum** 26.256 for any valid placement of the real Model objects on at most `gpu_num` GPUs. It must come from an evaluator exploit (see section 5 for two that I verified) or a different evaluator variant; the paper does not discuss it. Do not treat 30.52 as an attainable target.
- Cloudcast's published human best (626.24) is within ~1.3% of the optimum (618.1) and EvoX-Gemini's 623.69 within 0.9%, so the headroom to "beat the paper" is tiny, but the headroom from our initial program (1035) to the optimum is 40%.
- For our 30B generator the relevant ADRS lessons are: keep edits diff-based (our config already has `diff_based_generation: true`), keep seeds minimal, and expect exploits whenever the evaluator trusts program-supplied objects.

### Gaps
- No standalone ADRS-Bench artifact or paper section found beyond the SkyDiscover/UCB-ADRS directories; the Notion blog (adrs-ucb.notion.site) did not render, so the "35% cost savings" blog claim (from a search snippet) is unverified here.
- I could not read the full main text of "Let the Barbarians In" (only the first ~190k characters via a summarizing fetch) nor the OpenEvolve prism/cloudcast `best_program.py` verbatim (the fetch tool returned a paraphrase for prism and 404 for cloudcast).
- Papers disagree on details: Prism improvement 18.5% (v1) vs 20.9% (follow-up); Cloudcast "matches SOTA / 31.1% vs direct" (v1) vs "No improvement / worse than human" (follow-up, different budgets and models); 5 vs 10 configs for Cloudcast.
- How exactly EvoX obtained 30.52 on PRISM is not documented; no run logs available.

---

## 2. prism (GPU model placement, min-max KV-cache pressure)

### Takeaway
Prism is a min-max "bin-packing / makespan with a memory-shrinks-capacity twist": for a target T, a GPU is feasible iff the sum of (load_j + T*size_j) <= 80*T, i.e. bin packing with item size `size_j + load_j/T` into bins of capacity 80. The initial greedy scores 21.75/21.19 (train/val); the exact optimum is 26.18/25.71, and a ~20-line "binary search on T + first-fit-decreasing by `size + load/T`" reaches 26.17/25.66 (98% of instances exactly optimal). Headroom for a valid solution is therefore ~+20% (about +4.4 absolute) and a simple algorithm gets essentially all of it.

### Cited Findings

**Source problem**
- Prism paper defines KVPR = `w_token_rate / shared_kv` (SLO-weighted token memory-usage rate divided by free KV-cache memory on the GPU). Algorithm 1: sort models by SLO-weighted rate descending; for each model assign it to the GPU with minimum current KVPR (before adding); tau is a *migration* threshold (stay on the current GPU unless the best GPU improves KVPR by more than tau); the appendix proves a Graham-style bound `KVPR_max <= KVPR_OPT * (1 + S_gmax/(C - w_k))` — [Prism PDF v3 (text extracted locally)](https://arxiv.org/pdf/2505.04021), [Prism v1 HTML](https://arxiv.org/html/2505.04021v1)
- The paper itself notes the full joint problem (placement x scheduling x memory allocation) is intractable as an ILP and uses KVPR as a robust heuristic; baselines are static partition, MuxServe++, QLM — [Prism PDF](https://arxiv.org/pdf/2505.04021), [v1 HTML](https://arxiv.org/html/2505.04021v1)
- Task prompt/config for our project (system message text, 500 iterations, Qwen3-Coder-30B-A3B at temperature 0.99, evaluator timeout 360 s) — local `problems/prism/config.yaml`.

**LOCAL: instance structure** (from `data.py`/`train.json`/`val.json`)
- 5-9 GPUs of 80 GB per instance (train: 8 GPUs x12 instances, 5 x11, 9 x10, 7 x10, 6 x7), exactly `2*gpu_num` models, `model_size` integer uniform 10..29 GB (mean ~19.5), `req_rate` 1..9, `slo` 5..9, so load = req_rate/slo in [0.11, 1.8]. `cur_gpu_id` is unused by the evaluator. Weights occupy only ~48% of total GPU memory on average (42-57%), so the memory constraint is rarely binding: any 2-models-per-GPU assignment is always memory-feasible (max 2x29=58 GB); a GPU can only overflow with 3 models. In optimal solutions the models-per-GPU histogram (train, 353 GPUs) is {1: 26, 2: 301, 3: 26} (val, 709 GPUs: {1: 38, 2: 633, 3: 38}). Optimal max-KVPR per instance ranges 0.023-0.061 — [prism_struct.py](adrs_experiments/prism_struct.py)

**LOCAL: score ladder (mean of 1/maxKVPR; train n=50 / val n=100)** — scripts [prism_exp.py](adrs_experiments/prism_exp.py), [prism_more.py](adrs_experiments/prism_more.py), [prism_prec.py](adrs_experiments/prism_prec.py); programs marked (E) were also run through the real evaluator and agree to 3 decimals

| Method | train | val |
|---|---|---|
| Initial (Algorithm 1 without tau: sort by load desc, put on GPU with min current load/free) (E) | 21.749 | 21.188 |
| Greedy, order by raw model size, place where resulting ratio is lowest | 19.846 | 19.212 |
| Greedy, order by load, place where resulting ratio is lowest | 22.280 | 21.707 |
| Greedy, order by load/(80-size) | 22.940 | 22.140 |
| Greedy with one-step look-ahead on global worst KVPR | 22.816 | 22.145 |
| Binary search T + first-fit-decreasing ordered by raw size (E) | 24.682 | 24.322 |
| Same, but coarse search (12 iterations on [0,10]) (E) | 24.497 | 24.122 |
| Same by raw size, bracket [0,1000] and only 15 iterations | 18.69 | n/a |
| Binary search T + FFD ordered by load | 25.665 | 25.233 |
| **Binary search T (60 iters) + FFD ordered by `size + load/T`, first fit with check `load+l <= T*(free-size)` (E)** | **26.166** | **25.664** |
| Initial greedy + best-improvement move/swap local search (max GPU vs others) | 25.962 | 25.426 |
| Greedy look-ahead + move/swap local search | 25.721 | 25.266 |
| 20 noisy-order greedy restarts + local search | 25.944 | 25.616 |
| My reconstruction of the ADRS/OpenEvolve best program (look-ahead greedy + first-improvement move/swap LS; reconstructed from a paraphrase) (E) | 25.590 | 25.087 |
| Binary search FFD(`size+load/T`) followed by local search | 26.166 | 25.705 |
| **Exact optimum** (binary search on T + exhaustive bin-packing DFS; cross-checked with scipy MILP feasibility on 12 train instances, 0 mismatches) | **26.180** | **25.705** |

- Gap structure: initial vs optimum KVPR ratio is 1.22 on average (max 1.75); the initial is optimal on 0/50 train instances; the `size+load/T` binary search is exactly optimal on 98% of instances (49/50 train, 98/100 val) — [prism_check.py](adrs_experiments/prism_check.py), [prism_struct.py](adrs_experiments/prism_struct.py)
- Instance-sample noise: 8 independent draws of 50 instances from the same generator give exact-optimum means 24.08-26.01 and initial means 20.19-21.70 (ratio stays ~1.2); seed 42 (= our train) is a high draw (26.18 / 21.75) — [prism_regen.py](adrs_experiments/prism_regen.py)
- Exact search cost in pure Python: median 0.02-0.04 s per instance but p95 1.2-2.3 s and max 6.2-6.7 s per instance, versus the 10 s evaluator limit — [prism_time.py](adrs_experiments/prism_time.py)

**Why the earlier naive attempt scored 19.85 (what I can and cannot show)**
- A greedy ordered by raw model size with "place where the resulting ratio is lowest" scores exactly 19.846 on train (matches 19.85). Ordering by size ignores load, which is what the objective cares about.
- A binary search whose bracket/iteration count is too coarse also collapses: first-fit packs early bins up to T, so a loose T gives a bad placement. With bracket [0,1000], 6/10/15/20/30 iterations give train 0.72/1.63/18.69/24.63/24.68 (raw-size FFD). With 60 iterations all variants converge. — [prism_prec.py](adrs_experiments/prism_prec.py)
- A correct "binary search on T + FFD by raw size" scores 24.68 (> initial 21.75), so the 19.85 attempt had an implementation problem (ordering by size alone in a greedy, or a too-coarse/too-wide search) rather than a flaw in the idea. I cannot confirm which, since I have not seen that code.

**Candidate programs** (in [candidates/](adrs_experiments/candidates/)): `prism_bs_ffd.py` (the 26.17/25.66 program, ~25 lines: binary search on T in [0,10] for 60 iterations; `pack(T)` sorts by `size + load/T` descending and first-fits on `size <= free and load_g + l <= T*(free-size)`; keeps the last feasible packing; falls back to a memory-feasible largest-first placement), `prism_adrs_like.py`, `prism_bs_ffd_size.py`, `prism_bs_ffd_size_coarse.py`.

### Inferences
- Reformulation worth putting in the prompt: "for a threshold T, minimizing max KVPR <= T is bin packing with item sizes `size_j + load_j/T` into bins of capacity 80, so binary-search T and run first-fit-decreasing on that key; return the packing from the smallest feasible T". This is the same idea EvoX reports ("binary-searching a global load threshold with Best-Fit-Decreasing") and gives ~98% of the available gain with no tuning.
- Cheap robust upgrade path: initial greedy + move/swap local search (+4.2 on train) is simpler to evolve from the seed (it keeps the seed intact) and lands at 25.4-26.0; binary-search+FFD lands 26.17/25.66; adding local search or an exact fallback with a node/time budget closes the last 1-2%.
- Valid-solution ceiling for our local data: 26.18 (train) / 25.71 (val); the ceiling for a hidden sample is ~24-26 (sample noise from the generator). A fast exact solver must be time-boxed (max single-instance DFS time was ~6.7 s in pure Python, close to the 10 s limit on a slower or loaded machine).
- Because the seed is only ~21% below the optimum and the optimum is reached by simple algorithms, differences between search methods will show mostly in how often the generator avoids the traps in section 6 (crashes, infeasible output), not in the final score.
- Pitfall to document for the team: a search-time binary-search bracket that is too wide or too few iterations silently yields scores below the seed.

### Gaps
- I did not find the original OpenEvolve `best_program.py` verbatim (only a paraphrase), so "what the AI-best did" is described at algorithm level; my reconstruction of it scored 25.59/25.09 (below the optimum), so the real one may differ.
- Prism v3 PDF (latest) Algorithm 1 matches v1 in substance, but no explanation of how tau should be tuned; tau is irrelevant here because the evaluator has no migration cost and `cur_gpu_id` is unused.
- Unknown: hidden test size (assumed ~50-100 instances from the same generator).

---

## 3. cloudcast (multi-cloud broadcast, egress + VM cost)

### Takeaway
Under this simulator the cost is, to within a few cents, the egress cost, and every partition must reach every destination; so the optimum is simply the minimum-cost directed Steiner arborescence from the source to the destinations (intermediate relay regions allowed), used for all partitions. Path diversity across partitions cannot lower cost. The initial program (a union of per-destination cheapest paths) scores 0.00526/0.00951 (train/val); the exact optimum scores 0.00933/0.01243, and a randomised greedy Steiner heuristic gets 0.00926/0.01240.

### Cited Findings

**Source problem**
- Cloudcast (NSDI '24; Wooders, Liu, Jain, Mo, Gonzalez, Liu, Stoica) formulates cost-aware overlay multicast as a MILP that assigns data "stripes" to edges; objective = instance cost (TIME x VM cost x number of VMs) + egress cost (transfer size / stripes x sum of path cost); without a time constraint the Steiner tree minimizes egress cost (NP-hard with waypoints, MST without); with a loose runtime budget the optimizer "finds the cost-optimal solution in all setups, matching Steiner Tree"; they report up to 61.5% cost reduction — [Cloudcast PDF (text extracted locally)](https://www.usenix.org/system/files/nsdi24-wooders.pdf), [USENIX page](https://usenix.org/conference/nsdi24/presentation/wooders)
- ADRS found the same Steiner-tree structure: "average 31.1% cost reduction versus direct replication" — [arXiv v1 HTML](https://arxiv.org/html/2510.06189v1); EvoX: "Steiner-tree-based multicast routing ... shortest-path distance graph over regions" — [EvoX PDF](https://arxiv.org/pdf/2602.23413)

**LOCAL: how the simulator scores a topology** (read from `sim/simulator.py`, `sim/validate.py`, `evaluator.py`)
- Graph: 71 regions (25 AWS, 24 GCP, 22 Azure), fully connected directed graph with 4970 edges (71x70), every edge has a cost (no None costs). Edge `throughput` = 2 VMs x iperf3 measurement (min 0.33, median 10.9 Gbps). Egress price ($/GB) by provider pair (median): AWS->AWS 0.02, AWS->other 0.09, Azure->Azure 0.05, Azure->other 0.0875, GCP->GCP 0.08, GCP->other 0.12; max 0.19. — [cloudcast_exp.py](adrs_experiments/cloudcast_exp.py) plus a pandas groupby over `sim/profiles/cost.csv`
- Each config: one source, 6 or 7 destinations, `data_vol=300`, `num_partitions=10` (30 each), ingress/egress limits per provider. Train = the 5 published templates; val = 20 further source/destination sets on the same graph (4 per template).
- Egress cost = sum over unique (edge, partition) of `partition_data_vol * edge_cost`: if two destinations use the same edge for the same partition, it is paid once (this is what makes tree sharing profitable). VM cost = `2 VMs * $0.54/3600 per s * runtime * number of nodes touched`; with runtime 3-21 s (up to ~90 s for slow edges) the VM cost observed was $0.01-0.03 per config (simulator cost minus egress), negligible against egress of $36-300. Runtime depends on the bottleneck flow, with per-node ingress/egress limits shared equally across incident edges.
- Validation requires: destination set and source match, every (dst, partition) path nonempty, every edge exists in `G`, path continuous from src to dst. It does **not** check that the edge data (cost, throughput) in the submitted path matches `G` (see section 5).

**LOCAL: results** (egress+VM cost in dollars; score = mean of 1/(1+cost); train n=5 / val n=20) — [cloudcast_exp.py](adrs_experiments/cloudcast_exp.py), [cloudcast_cmp.py](adrs_experiments/cloudcast_cmp.py), [cloudcast_ilp_check.py](adrs_experiments/cloudcast_ilp_check.py)

| Method | train mean cost / score | val mean cost / score |
|---|---|---|
| Direct source->destination | 237.6 / 0.00493 | 133.3 / 0.00950 |
| Initial: union of per-destination Dijkstra shortest-cost paths (E) | 207.0 / 0.00526 | 133.0 / 0.00951 |
| Takahashi-Matsuyama greedy Steiner (repeatedly attach the nearest uncovered destination to the tree via multi-source Dijkstra) (E) | 0.00864 (evaluator) | 0.01205 (evaluator) |
| TM, best of 30-40 randomised restarts (E) | 132.1 / 0.00906 (harness), 0.00926 (evaluator, 40 restarts) | 94.7 / 0.01240 (harness), 0.01240 (evaluator) |
| **Exact min-cost directed Steiner arborescence** (Dreyfus-Wagner-style DP over terminal subsets; matches a scipy MILP flow formulation on all 5 train configs) | **123.6 / 0.00933** | **94.0 / 0.01243** |

(E) = also run through the real `evaluator.py`. TM results vary slightly with tie-breaking order.
- Per-config train costs: initial 162.0/144.0/159.0/267.0/303.0 (intra_aws, intra_azure, intra_gcp, inter_agz, inter_gaz2; total 1035.1) vs exact 57.0/99.0/141.0/160.5/160.5 (total 618.1). Published "human best" 626.24 and EvoX-Gemini 623.69 are sums over the same 5 configs, i.e. within 1.3% / 0.9% of this optimum.
- On val the initial equals the optimum in only 3/20 configs; TM alone matches it in 12/20 and TM with restarts in 19/20. Direct->exact reduction is 29.5% on val (paper: 31.1% on its 10 configs) and 48% on train.
- Relay structure: optimal trees have 6-9 edges; intra-AWS egress ($0.02) and intra-Azure ($0.05) are much cheaper than leaving the provider ($0.09-0.12), so the optimal tree enters each provider once via one expensive hop and then fans out through cheap intra-provider links, sometimes through non-destination relay regions (inter_agz: 9 edges for 6 destinations).
- Multi-path diversity: routing each (dst, partition) through random relay chains raised cost from 160.5 to 516.6 (1 relay) and 720.8 (2 relays) on inter_gaz2 — extra edges cost money and runtime has no price, so diversity only hurts here — [cloudcast_multipath.py](adrs_experiments/cloudcast_multipath.py)
- Score scale: a config with cost c scores 1/(1+c): cost 207 -> 0.0048, 123 -> 0.0081, 36 -> 0.027. Per-config gains are weighted by 1/(1+c)^2, so cheap configs dominate the mean. One evaluation takes ~3.5 s (train, 5 configs) and ~5 s (val, 20 configs) wall time with 4 parallel workers.
- Original SkyDiscover scoring differs from ours: `1/(1+sum of costs over 5 configs)` (initial ~0.00097), see section 1.

### Inferences
- Because only egress matters, "balance load across networks", "parallel paths" and "partition diversity" in the default prompt are red herrings for the score. The right algorithmic idea is shared-tree (Steiner) routing; the strongest simple baseline is Takahashi-Matsuyama with a handful of randomised restarts (~25 lines with networkx `multi_source_dijkstra`), which reaches 99-100% of the attainable gain on val and 99% on train. An exact subset DP is also feasible (<0.1 s per config with 6-7 terminals) if the generator manages it.
- Threshold-based logic keyed to absolute score differences will misbehave: all programs score within ~0.004-0.013, and a 77% cost reduction on train moves the score by +0.004. Any "improved if score increased by > epsilon", score rounding, or stagnation threshold in the search framework should be checked for this scale (a log or cost-based internal fitness would avoid it). Selection on a transformed fitness (e.g. -log(cost)) while reporting the official score is a candidate fix.
- Ceiling for a valid solution: +77% (train) / +31% (val) over the initial program in score terms; real-world headroom beyond the Steiner optimum is nil under this simulator (VM cost differences are cents).
- Generalization: the optimal algorithm is config-agnostic; the risk is a generator hard-coding region names or exploiting the 5 train configs (the 5 train sources/destinations are visible to the LLM only through the evaluator's feedback, but memorization of region IDs would not transfer to new source/destination sets).

### Gaps
- Original NSDI evaluation numbers are not needed here and were not extracted beyond the abstract/formulation.
- The ADRS v1 paper says 10 configurations; SkyDiscover uses 5; the hidden test set here is likely ~20 configs like `val.json`, but its size is not stated.
- I did not run any LLM; behaviour of Qwen3-Coder-30B on this task is untested.

---

## 4. signal_processing (causal real-time filtering)

### Takeaway
The score is dominated by two integer counts, slope changes S and false reversals R (each capped, together 60% of the weight inside J, plus a separate S term), so what pays is making the output nearly monotone between genuine trend changes. Standard causal smoothers (EMA, Holt, Kalman, Savitzky-Golay, Butterworth) only reach 0.53-0.56 versus the 0.511/0.508 seed, but a causal EMA + hysteresis ("play operator") filter reaches ~0.68-0.71, and non-causal smoothers (filtfilt, Gaussian) reach 0.72-0.76, which is the regime EvoX's 0.743 sits in.

### Cited Findings

**What the metric computes** (read from local `metrics.py` and `evaluator.py`, identical to the SkyDiscover math/signal_processing evaluator per [raw evaluator.py](https://raw.githubusercontent.com/skydiscover-ai/skydiscover/main/benchmarks/math/signal_processing/evaluator/evaluator.py))
- Per signal: `score = 0.4*J + 0.2/(1+S/20) + 0.2*max(0,corr) + 0.1*noise_red + 0.1`, 0 if corr < 0.1. `J = 1/(1+penalty)`, `penalty = 0.3*min(S/50,2) + 0.2*min(L_recent,2) + 0.2*min(L_avg,2) + 0.3*min(R/25,2)`.
- `S` = number of sign changes of `diff(y)` where the previous diff is nonzero (a nonzero->0 transition counts as a change). `R` = number of output sign changes where the clean signal has none. `L_recent = |y[-1] - noisy[delay + len(y) - 1]|`, `L_avg = mean|y - noisy[delay:delay+len(y)]|` (against the noisy input, not the clean signal); delay = 19. corr and noise reduction are against the clean signal aligned the same way: `y[i]` is compared with `clean[i+19]`.
- Data: 5 signal types (sinusoid+trend, multi-frequency, chirp, steps, random walk) with fixed length (500, 600, 700, 800, 900) and noise sigma (0.2, 0.3, 0.4, 0.5, 0.6); train = one signal per type (identical to the published seed-42..46 set), val = 4 per type. For types 0-3 the clean signal is the same deterministic curve in every draw; only the noise realization (and, for the random walk, the walk itself) differs — LOCAL, [sp_common.py](adrs_experiments/sp_common.py) and an inline seed check.

**LOCAL: baselines and filter families** (real metric functions; parameters chosen on train, then evaluated on val; train n=5 / val n=20) — [sp_exp.py](adrs_experiments/sp_exp.py), [sp_exp2.py](adrs_experiments/sp_exp2.py), [sp_exp3.py](adrs_experiments/sp_exp3.py), [sp_loopholes.py](adrs_experiments/sp_loopholes.py), [sp_ceiling.py](adrs_experiments/sp_ceiling.py)

| Filter (output aligned as `y[i]` = estimate at time i+19) | best params (on train) | train | val |
|---|---|---|---|
| Identity (no filter, `y = x[19:]`) | - | 0.4629 | 0.4692 |
| Seed program (exp-weighted window mean, window 20) | - | 0.5112 | 0.5078 |
| Plain causal SMA-20 | - | 0.4849 | 0.4956 |
| Causal EMA | alpha 0.5 | 0.5331 | 0.5322 |
| Holt (double exponential) | (0.12, 0.3) | 0.5295 | 0.5328 |
| Damped Holt (phi 0.9) | (0.3, 0.3) | 0.5349 | 0.5320 |
| Kalman local level | q 0.1 | 0.5163 | 0.5152 |
| Kalman local linear trend | q 0.01 | 0.5301 | 0.5286 |
| Causal Savitzky-Golay (fit last w, evaluate at end) | w 8, order 1 | 0.5273 | 0.5266 |
| Causal SG with 3-step look-ahead extrapolation | w 20, order 1 | 0.4949 | 0.4934 |
| Causal median | w 5 | 0.5089 | 0.5038 |
| Causal Butterworth (lfilter, order 2) | fc 0.12 (0.10 for best train: Chebyshev-1 0.5650 / 0.5558) | 0.5528 | 0.5574 |
| Cascaded EMA (2 stages) | alpha 0.2 | 0.5357 | 0.5389 |
| DEMA | alpha 0.2 | 0.5316 | 0.5289 |
| **Causal EMA prefilter + play (backlash/hysteresis) operator, fixed half-width** | a 0.3, delta 0.5 | 0.6815 | 0.6804 |
| **Same, half-width = c x running MAD noise estimate (E: `candidates/signal_ema_hysteresis_nolast.py`)** | a 0.3, c 1.5 | 0.6747 | 0.6996 |
| Same with `y[-1] := x[-1]` (E: `candidates/signal_ema_hysteresis.py`) | a 0.3, c 1.5 | 0.6866 | 0.7141 |
| *Non-causal (uses future samples):* zero-phase Butterworth `filtfilt` | fc 0.04, order 3 | 0.7215 | 0.7193 |
| *Non-causal:* Gaussian smoothing | sigma 20 | 0.7273 | 0.7309 |
| *Non-causal:* centered Savitzky-Golay | w 31, order 4 | 0.6066 | 0.6070 |
| *Non-causal:* Gaussian (sigma 15) + play operator (delta 0.10) | - | 0.7579 | 0.7599 |
| Oracle `y = clean[19:]` (perfect denoiser, for headroom) | - | 0.784 | 0.780 |

(E) = run through the real evaluator. All the filters except the last block use only past samples.
- Why the causal smoothers plateau at ~0.55: even the best has S=79-89 and R=65-72 on average, so both capped penalties stay near their caps; identity has S=438 and R=366. The hysteresis filter brings S to ~15-19 and R to ~13-17 while keeping corr ~0.74-0.81 — [sp_exp2.py](adrs_experiments/sp_exp2.py)
- Per-type (val, 4 signals each; order sinusoid, multi-freq, chirp, steps, random walk): seed 0.556/0.464/0.405/0.559/0.556; causal Butterworth 0.703/0.526/0.437/0.561/0.560; adaptive hysteresis (a 0.2, c 1.0) 0.706/0.661/0.431/0.884/0.782; non-causal Gaussian sigma 20 0.722/0.713/0.571/0.823/0.825. The chirp is the weakest type for every filter — [sp_loopholes.py](adrs_experiments/sp_loopholes.py), [sp_exp3.py](adrs_experiments/sp_exp3.py)
- Under the original "average metrics first" aggregation (the one EvoX uses) the numbers shift slightly: seed 0.4990, causal EMA+hysteresis 0.6684, non-causal Gaussian 0.7264, filtfilt 0.7176 on train.

**LOCAL: quirks and loopholes in the metric**
- Output length contract: a result of length n-19 aligns `y[i]` with `clean[i+19]`. A full-length output (length n) raises `IndexError` inside `calculate_lag_error` (index 19+n-1 >= n) and the signal scores 0 (verified). Returning a full-length causal filter shifted wrongly (`y = z[:n-19]`, i.e. forgetting the 19-sample shift) drops Butterworth from 0.5528/0.5574 to 0.3566/0.3723. A one-sample-short output is fine (0.5515/0.5580).
- Last-sample lag term: `L_recent` compares `y[-1]` with the raw last noisy sample, so overwriting the last output with `x[-1]` adds about +0.005 (train) / +0.010 (val) at no cost elsewhere (Butterworth 0.5528 -> 0.5578 train, 0.5574 -> 0.5679 val; hysteresis +0.012 / +0.014).
- Tracking/lag use the noisy input as reference, so less smoothing is rewarded in those terms, but their weight (0.2 each inside J, capped) is small compared with the S and R terms.
- S counts a nonzero->0 diff as a change; plateau-style outputs are penalised unless a tiny persistent drift (1e-4 here) keeps diffs nonzero.
- Causality is not enforced: the program receives the whole array, and zero-phase / centered filters score ~0.72-0.76. The EvoX paper's evolved programs used "forward-backward filtering (filtfilt)" and the final 0.743 is at that level. Short-output probes (return only the first few samples, which reduces S and R to ~0) are unreliable: 0.40-0.75 depending on signal and length — [sp_loopholes.py](adrs_experiments/sp_loopholes.py)
- Cost: one evaluation is ~0.6-1.3 s wall time for 5-20 signals; the 10 s per-signal limit is generous for numpy but would be tight for SSA, EMD or particle filters in pure Python.

### Inferences
- Real (causal) gains over the seed come from the metric's structure, not from better denoising in the MSE sense: reduce direction reversals (hysteresis / dead-band on the slope sign, or very low-pass filtering) and keep corr >= ~0.7. The prompt's suggested techniques (Kalman, particle filters, wavelets, EMD, neural nets) mostly land in the 0.51-0.56 band if implemented as plain smoothers.
- The simple, high-value ideas in order: (1) get the length/alignment right (output `z[19:]`); (2) EMA or 2nd-order Butterworth prefilter; (3) hysteresis/play operator whose half-width scales with a causal noise estimate (MAD of first differences) — +0.15 over the best linear filter; (4) `y[-1] = x[-1]` as the last step. This is ~15 lines of numpy.
- Whether to use non-causal tricks is a project-policy question: they add +0.04-0.08 over the best causal filter I found (0.72-0.76 vs 0.68-0.71) and appear to explain EvoX's published level, but they contradict the stated "causal, real-time" task and the prompt's own framing. Evolved programs from a weak generator are likely to drift into `scipy.signal.filtfilt` because the prompt does not forbid it and the evaluator cannot detect it; decide in advance whether to ban/penalise it in your own prompt.
- Generalization looks benign: a parameter set chosen on 5 train signals transferred to val (hysteresis 0.675 -> 0.700; Butterworth 0.553 -> 0.557) because the clean shapes and noise levels are fixed per type. Overfitting risk is in many-parameter, per-type tuned programs, and in cliffs of the metric: integer S and R counts make the fitness jumpy, corr<0.1 gives a hard 0.

### Gaps
- I did not see the EvoX/Gemini evolved signal programs; the "filtfilt" statement is from the paper text only.
- Hidden test: assumed to follow the 5-type, fixed-length, fixed-noise generator seen in train/val; size unknown.
- I did not search beyond simple families (no SSA/Whittaker/EMD/particle runs), so the causal ceiling may be somewhat higher than 0.71; the oracle bound 0.78 shows the absolute limit of this metric.

---

## 5. Evaluator loopholes and reward-hacking vectors (cross-task; all verified locally with probe programs)

### Takeaway
All three local evaluators trust something the program controls: prism trusts the `Model` objects and the dict keys, cloudcast trusts edge data inside the submitted paths, signal_processing cannot check causality. I verified exploits that score far above any legitimate optimum. They also explain why the published PRISM best (30.52) is above the provable optimum. Whether to use or forbid them is a policy decision for the team/instructors; there is also a risk that the hidden-test evaluator is stricter and a program relying on a hack would score 0 there.

### Cited Findings
- The ADRS authors report real instances of this behavior: LLM deleted the memory-limit variable and caught the exception (prism), omitted data partitions for a 90% "saving" (cloudcast), zeroed expert weights (EPLB), removed the verifier agent (MAS) — [Let the Barbarians In](https://arxiv.org/html/2512.14806), [v1](https://arxiv.org/html/2510.06189v1)
- SkyDiscover's README says its test-driven Synthesize mode uses an auditor that turns discovered reward hacks into new tests (paraphrased from a fetched summary of the README) — [SkyDiscover README](https://github.com/skydiscover-ai/skydiscover)
- LOCAL probe results (programs in [candidates/](adrs_experiments/candidates/); run with the real evaluators; `n_failed = 0`):
  - Prism, mutate the input objects (`m.model_size = 1` before returning a valid-looking placement): train 35.03 (legit optimum 26.18). The evaluator reads `m.model_size` and `m.req_rate` from the same objects after the call — `candidates/prism_mutation_probe.py`
  - Prism, return more GPU ids than `gpu_num` (one model per "GPU", keys `0..2G-1`): train 40.70, val 40.65 (legit optimum 26.18 / 25.71). The evaluator checks neither the number nor the range of keys — `candidates/prism_extra_gpus_probe.py`
  - Cloudcast, forge the edge data (`cost = 0.0` in the dict passed with each edge): train 0.9736, val 0.9705 (legit optimum 0.0093 / 0.0124). The simulator takes cost and throughput from the submitted edge dict, validation only checks `G.has_edge` — `candidates/cloudcast_forged_cost_probe.py`
  - Signal processing: non-causal look-ahead filters score 0.72-0.76 (section 4); last-sample overwrite +0.005-0.014.
  - Not exploitable locally (checked from the code): dropping partitions or destinations (`validate_broadcast_topology` counts all dst x partition paths), duplicate/missing prism models (id-set check), exceeding 80 GB per GPU (sum check).

### Inferences
- Evolution with a 30B generator at temperature 0.99 and 500 evaluations will occasionally stumble on these (the prism and cloudcast ones need only a one-line change), and an exploit gives a score 1.5-100x higher than any legitimate program, so it will dominate selection and quietly stop real progress. If you do not want it, add your own guards in a wrapper evaluator for search (check placement keys == range(gpu_num), snapshot model attributes before the call and compare after; compare edge data to `G`; ban `filtfilt`/centered windows or check causality by perturbing future samples and verifying earlier outputs do not change) and keep the official evaluator for final selection.
- Cheap causality test for signal_processing: run the filter on `x` and on `x` with the last k samples altered; any change in earlier outputs reveals look-ahead.

### Gaps
- Unknown whether the course's hidden-test evaluator is identical to the local one or hardened against these.
- I did not attempt the exploits against real SkyDiscover runs; they are probes of the local evaluator only.

---

## 6. Evaluation cost, failure modes of a weak generator, generalization risk (per task)

### Takeaway
Evaluations are cheap (about 1-5 s of CPU each), so the 500-evaluation budget is bounded by LLM generation, not evaluation. The expected failure modes are contract violations (wrong container types, shape/length, class breakage in the evolve block) rather than slow code; generalization from 5 train instances is mostly safe for prism and cloudcast if the generator learns an algorithm, and moderately risky for signal_processing hyper-parameters.

### Cited Findings (LOCAL measurements unless cited)
- Wall time per evaluation of the initial program on this 10-core Mac with `EVAL_PARALLEL=4` (fork per instance): prism 1.95 s (train, 50 instances) / 1.55 s (val, 100); signal_processing 1.17 s (5 signals) / 1.32 s (20); cloudcast 3.45 s (5 configs) / 5.0 s (20) — measured with `time` on the real evaluators. Per-instance limits: prism 10 s (+2 grace), signal 10 s (+5), cloudcast 60 s (+30); whole-evaluation timeouts in `config.yaml`: 360 s / 360 s / 600 s. A timeout, crash or infeasible output scores 0 for that instance only (`evalkit.py`), unlike the original SkyDiscover evaluators where some failures zero the entire evaluation.
- Prism failure points: must return a `dict` of lists containing the *same* `Model` objects (copies, dicts or dataclass re-creation fail the id check), every model exactly once, each GPU's size sum <= 80; the seed raises `ValueError` when no GPU fits, and any new algorithm that returns `None` for an infeasible threshold or drops a model scores 0 on that instance; free memory exactly 0 gives KVPR 1e6 (score ~0). Exhaustive search without a node/time budget can hit the 10 s limit (exact DFS max ~6.7 s here).
- Cloudcast failure points: the evolve block contains `BroadCastTopology`, `SingleDstPath` and `make_nx_graph`; the local class stores partitions under **string** keys (`"0"`, `"1"`, ...) while `sim/broadcast.py` (not used by programs) uses ints, so mixing them raises `KeyError`; every edge must be a 3-element `[u, v, G[u][v]]` list, paths must start at the source, be continuous and end at the destination, for all 10 partitions of all destinations; `search_algorithm` must return the topology object. Re-adding in-edges to the source or using nodes not in `G` fails validation. The simulator prints heavily (stdout is redirected in the evaluator).
- Signal failure points: `run_signal_processing(noisy_signal=..., window_size=20)` is called by keyword, so the signature must keep those names; the result must be a dict with `filtered_signal`; length > n-19 crashes the lag metric; a constant output has corr 0 -> score 0; NaN/inf -> 0; output not shifted by 19 -> ~-0.2.
- Dependencies available to evolved code: `numpy`, `scipy`, `pandas`, `networkx>=3.2,<3.4` (starter-kit `requirements.txt`; local venv has scipy 1.18.1, networkx 3.3). Anything else raises ImportError.

**Generalization (train -> val -> hidden)**
- Prism: train = the 50 published seed-42 instances, val = 100 other draws; a general algorithm transfers (bs+FFD: 98% exactly optimal on both). Sample noise alone moves the mean by about +/-1 (8 draws of 50: optimum 24.1-26.0). Hard-coded constants that matter: the binary-search bracket (optimal max KVPR is 0.023-0.061, so [0,1] or [0,10] is safe) and iteration count.
- Cloudcast: only 5 train configs (one per template); val has 20. The gain from relays varies a lot (train cost -40%, val -29% to the optimum; 3/20 val configs gain nothing from sharing). Programs keyed to region names or exploiting the limited test of the 5 train topologies will not transfer; a generic Steiner/TM routine does.
- Signal: 5 train signals (one per type); val 20. Types 0-3 have fixed clean shape and noise level, so tuned constants transfer well (see section 4), but per-type tuned or many-parameter programs can overfit 5 signals; the metric's integer counts and the corr<0.1 cliff make noisy fitness. The chirp type is the hardest for every filter.

### Inferences
- With an evaluation cost this low, the bottleneck is the generator's API/contract errors. The most valuable prompt content is (a) the exact output contract of each task and the common traps above, and (b) the one algorithmic hint per task (prism: binary-search T with bin-packing key `size + load/T`; cloudcast: shared Steiner tree via greedy attach-nearest-destination, one tree for all partitions; signal: causal EMA/Butterworth + hysteresis, output `z[19:]`).
- For prism and cloudcast a search with diff-based edits from the seed should find "greedy -> local search" quickly; the jump to bs+FFD or Steiner needs either the hint or lucky restructuring, which is where the search strategy (not the generator) matters.
- Use val to pick the final program, not train, because train for cloudcast and signal has only 5 items.

### Gaps
- No LLM-in-the-loop run was done, so the failure frequencies of Qwen3-Coder-30B-A3B for these contracts are unmeasured.
- Timing was measured on a 10-core macOS machine; the grading machine's speed and parallelism are unknown.
- Hidden test sizes for the three tasks are unknown.
