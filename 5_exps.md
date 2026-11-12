# Five Search-Procedure Experiments on ShinkaEvolve (`5_exps.md`)

All five experiments share the exact same foundation as the context-budgeted ShinkaEvolve baseline (`skydiscover` branch):
- **Generator:** Fixed `Qwen3-Coder-30B-A3B-Instruct` (BF16, `temperature = 0.99`, `top_p = 0.95`, `max_tokens = 8000`).
- **Evaluation budget:** Strictly **500 evaluated proposals** (`num_generations = 501`, where generation 0 is the provided `initial_program.py` seed). Any evaluations spent in pre-passes or constant-tuning phases are deducted directly from the 500-evaluation budget.
- **Prompt token budget:** Enabled (`--prompt-budget`, max 13,384 input tokens out of the 16,384-token vLLM context window, leaving $\ge 3,000$ tokens for the model reply).

---

## Summary Table Across All 5 Experiments

Validation scores (`combined_score` on `--split val`) of the selected train-best program from each 500-evaluation run (with train best and valid-program rate `correct / 500` in parentheses):

| Benchmark Task | Seed Val | `budget` Baseline | Exp 1: `diverse_init` | Exp 2: `forcing_rewrite` | Exp 3: `parameter_tuning` | Exp 4: `tie_aware` | Exp 5: `evaluator_diagnosis` | Best Experiment (Val) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`circle_packing_rect`** | 0.0000 | 0.9379 *(83.8%)* | **0.9984** *(82.6%)* | 0.9980 *(72.4%)* | 0.9898 *(75.8%)* | 0.9922 *(91.8%)* | 0.9739 *(61.8%)* | **Exp 1: `diverse_init` (`0.9984`)** |
| **`heilbronn_triangle`** | 0.0000 | 0.7015 *(92.8%)* | 0.6850 *(93.6%)* | 0.8438 *(85.2%)* | 0.7819 *(93.6%)* | 0.8300 *(87.4%)* | **0.8831** *(93.0%)* | **Exp 5: `evaluator_diagnosis` (`0.8831`)** |
| **`prism`** | 21.1879 | 25.3971 *(90.2%)* | 25.3584 *(87.6%)* | 25.64\* *(76.8%)* | 25.3018 *(94.4%)* | 25.6143 *(92.2%)* | **25.6653** *(92.8%)* | **Exp 5: `evaluator_diagnosis` (`25.6653`)** |
| **`signal_processing`** | 0.5078 | 0.6839 *(74.6%)* | 0.6864 *(84.4%)* | 0.7096 *(60.4%)* | **0.7099** *(87.2%)* | 0.6106 *(91.4%)* | 0.6630 *(84.4%)* | **Exp 3: `parameter_tuning` (`0.7099`)** |
| **`cloudcast`** | 0.0095 | 0.0111 *(74.0%)* | 0.0116 *(86.8%)* | 0.0115 *(76.6%)* | 0.0116 *(92.8%)* | **0.0121** *(94.4%)* | 0.0116 *(90.4%)* | **Exp 4: `tie_aware` (`0.0121`)** |

*\*Note on `prism` in `forcing_rewrite`: At generation 134, a `family_rewrite` program (`genetic_model_placement`) iterated over `range(len(models))` ($2 \times \text{gpu\_num}$ GPUs) instead of `range(gpu_num)`, scoring `40.65` because `problems/prism/evaluator.py` did not check `gpu_id < gpu_num`. The best honest program in that run scored `26.1802` train (`~25.64` val).*

---

## Experiment 1: Paradigm-Diverse Initialization + Island Halving (`diverse_init` branch)

### 1. Motivation & Hypothesis
In standard ShinkaEvolve, evolution starts from a single seed program copied across 2 islands (`CopyInitialProgramIslandStrategy`), and 60% of calls are small `SEARCH`/`REPLACE` diffs. Consequently, early generations hill-climb into whichever algorithmic basin the seed already occupies (or the very first working rewrite found), causing all islands to converge to the same paradigm early in the run.
- **Hypothesis:** Explicitly ideating $K=8$ algorithmically distinct families up front, seeding each family in its own isolated island via full-program rewrites, and progressively halving the islands by best score at generations 100 and 200 will prevent single-basin collapse and reach a higher final plateau.

### 2. Method & Implementation (`shinka/core/diverse_init.py`, `shinka/database/islands.py`)
1. **One-Shot Paradigm Ideation (1 LLM call, 0 evaluations):**
   - Before generation 1, `ShinkaEvolveRunner._run_diverse_init_prepass` strips the conflicting `"HOW TO REPLY (SEARCH/REPLACE blocks only)"` tail from the task prompt and queries the 30B generator once to propose distinct algorithmic paradigms as structured JSON (`name`, `summary`, `key_mechanism`).
   - Proposals are deduplicated by normalized snake_case name and token Jaccard similarity ($>0.65$) into $K=8$ families (saved in `<output>/diverse_init_ideation/families.json`).
2. **Pre-Pass Family Full-Rewrite Attempts ($8 \times 3 = 24$ evaluations from the 500 budget):**
   - The database is configured with `num_islands = 8` (one island per paradigm family).
   - For each family $i \in \{0, \dots, 7\}$, the runner makes $M=3$ full-rewrite attempts starting from the seed program (`generations 1..24`) with distinct variation instructions (canonical implementation, structural/multi-stage variant, and multi-start variant), repairing unclosed ```` ```python ```` fences ending with `</CODE>` before applying.
   - All valid candidates for family $i$ are evaluated and inserted directly into `island_idx = i`. If a family gets $0/3$ valid programs, a non-evaluated fallback copy of the seed (`_is_island_copy = True`) is placed on island $i$ so all 8 islands start initialized.
3. **Successive Island Halving at Generations 100 and 200:**
   - At generation 100 ($8 \to 4$ islands) and generation 200 ($4 \to 2$ islands), `CombinedIslandManager.perform_halving_if_due` ranks all active islands by their best `combined_score` among correct programs (tie-broken by mean correct score).
   - The bottom half of islands are marked retired in SQLite `metadata_store` (`retired_islands`). Retired islands are excluded from `get_initialized_islands()` and `ElitistMigrationStrategy`, concentrating the remaining evaluations on the winning paradigms.

### 3. Key Results & Bottleneck Analysis
- **What worked:**
  - **Massive breakthrough on `circle_packing_rect` (`0.9379 -> 0.9984` val):** All 8/8 families produced valid packings in the 24-eval pre-pass (`sequential_quadratic_programming` hit `0.8457`, `multi_start_nelder_mead` hit `0.7101`, `network_flow_based_relaxation` hit `0.6753`, `constraint_propagation_and_backtracking` hit `0.5727`). By generation 100, best score reached `0.9908` (vs. `0.7989` in baseline), and islands I0 and I5 carried the run to `0.9984`.
  - **Strong early jump on `heilbronn_triangle` (`best@100` rose from `0.6713 -> 0.7799`, train best `0.8302` vs `0.7015` baseline)** and **`cloudcast` (`0.0111 -> 0.0116` val)**.
- **Bottleneck:**
  - On tasks with strict undocumented wrapper calls outside `EVOLVE-BLOCK` (`signal_processing`, where `run_signal_processing` calls `process_signal(x, w, "enhanced")` with 3 arguments), **0/8 families (`0/24` pre-pass attempts)** passed validation because zero-shot full rewrites dropped the 3rd argument of `process_signal`.

---

## Experiment 2: Family-Forcing Rewrite Operator (`forcing_rewrite` branch)

### 1. Motivation & Hypothesis
In baseline ShinkaEvolve, large score jumps come from rare structural rewrites, but after generation ~100 the archive fills with high-scoring variants of a single algorithm family. Even when the `full` rewrite operator is sampled, the model sees the parent program and inspiration programs from the same family and merely rewrites the same algorithm with minor variations.
- **Hypothesis:** Tagging every program with a `# FAMILY: <name>` header (at zero extra LLM call cost) and dedicating 15% of operator draws to a **`family_rewrite` operator** that shows the model all families tried so far with their best scores—and forces it to implement a *different* family from the incumbent—will sustain structural exploration and new records after generation 100.

### 2. Method & Implementation (`shinka/core/family_rewrite.py`, `shinka/core/sampler.py`)
1. **Free `# FAMILY: ...` Header on Every Program:**
   - Every prompt format (`diff`, `full`, `cross`, `family_rewrite`) instructs the model to place `# FAMILY: <snake_case_algorithm_family>` as the first line inside `EVOLVE-BLOCK-START`.
   - If an edit omits `# FAMILY:`, `ensure_family_comment_in_code` infers a concise family label from the `<NAME>` tag, solver keywords in the AST/code, or parent family and injects `# FAMILY: ...` automatically before evaluation, storing `"family"` and `"parent_family"` in `program.metadata`.
2. **Database Family Ledger (`get_tried_families_summary_async`):**
   - Before each proposal, `AsyncProgramDatabase` aggregates all distinct `# FAMILY:` tags in `programs.sqlite`, computing the total attempts, valid count, and best `combined_score` for each family (`families tried and their best scores: ...`).
3. **The `family_rewrite` Operator (15% of calls):**
   - Operator probabilities are scaled from `[diff: 0.60, full: 0.30, cross: 0.10]` to `[diff: 0.51, full: 0.255, cross: 0.085, family_rewrite: 0.15]`.
   - When `family_rewrite` is sampled, `PromptSampler` strips conflicting `"SEARCH/REPLACE only"` instructions from the task prompt, presents the incumbent's family and the table of all tried families and their best scores, and instructs the model to write a complete program using a **fundamentally different algorithmic family from the incumbent**.

### 3. Key Results & Bottleneck Analysis
- **What worked:**
  - **100% family-switch compliance:** Across 71–87 `family_rewrite` calls per task, the model switched to a new family name on 100% of calls, exploring 117–172 distinct named families per run.
  - **Sustained late discoveries:** On `heilbronn_triangle`, `forcing_rewrite` achieved **10 new best records after generation 100** (vs. only 1 in baseline), lifting validation score from `0.7015 -> 0.8438`.
  - **Top scores on `circle_packing_rect` (`0.9980` val, `0.9993` train)** and **`signal_processing` (`0.7096` val, up from `0.6839` baseline)**.
- **Bottleneck:**
  - **Low first-shot validity of forced rewrites:** Because `family_rewrite` forbids reusing the working incumbent's structure, its valid rate is lower than `diff` (`58.2%` on `circle`, `51.7%` on `cloudcast`, `43.4%` on `prism`, and `0%` on `signal_processing`). Moreover, brand-new families rarely beat a heavily tuned incumbent on their first evaluation; instead, they act as diversity injectors in the archive that subsequent `diff` and `cross` calls refine into new records.

---

## Experiment 3: AST Log-Scale Parameter-Tuning Operator (`parameter_tuning` branch)

### 1. Motivation & Hypothesis
Late in an evolutionary run, the LLM spends many `diff` calls nudging numerical constants (`initial_temp = 0.2 -> 0.15`, `cooling_rate = 0.995 -> 0.999`, `max_iter = 1000 -> 2500`, filter thresholds, penalty weights). Using a 30B LLM to guess floating-point constants via text diffs is sample-inefficient compared to black-box numerical optimization.
- **Hypothesis:** Extracting tunable numeric literals from the top-3 programs via AST analysis (excluding indices, array shapes, tolerances, and random seeds) and running a log-scale coordinate + diagonal-CMA tuner at generations 150 and 350 (~40 evaluations total, 0 LLM calls) will capture late micro-gains more systematically.

### 2. Method & Implementation (`shinka/core/param_tuner.py`, `shinka/core/async_runner.py`)
1. **AST-Based Numeric Literal Extractor (`extract_tunable_literals`):**
   - Parses only the `EVOLVE-BLOCK` AST and records exact character spans (`lineno`, `col_offset`, `end_lineno`, `end_col_offset`) of numeric constants.
   - **Strict exclusion filters:** Excludes subscripts/slices (`a[0]`, `a[:, 2]`), arguments to shape/seed/index functions (`seed`, `zeros`, `ones`, `reshape`, `arange`, `range`, `len`, `randint`, `clip`), problem-fixed invariants (`11`, `21`, `80`, `90/180/360`, `window_size=20`, `max_perimeter=2.0`), tolerances ($\le 10^{-4}$), and `1.0 - x` complements.
   - Ranks remaining literals by context priority (named hyperparameters like `initial_temp`, `cooling_rate`, `max_iter`, `alpha`, `sigma`, `smoothness`, `variance`, `radius`), selecting up to 12 parameters per program.
2. **Log-Scale Coordinate + Diagonal-CMA Optimizer (`LogScaleParamOptimizer`):**
   - Perturbs parameters via a log-scale vector $z \in [-1.25, +1.25]^D$:
     - Positive floats: $v = v_0 \exp(z)$.
     - Near-1 rates ($v_0 \in [0.85, 1.0)$, e.g. `cooling_rate = 0.999`): tunes the gap $1 - v = (1 - v_0)\exp(z)$ on a log scale so $v$ remains strictly in $(0.5, 0.999999)$.
     - Integers (`max_iter`, `max_stagnation`): rounds $v_0 \exp(z)$ with a minimum $\pm 1$ step when $|z| \ge 0.15$.
   - Runs coordinate line probes along top parameter axes first, followed by adaptive diagonal CMA-ES draws around the best parameter vector.
3. **Scheduled Phases at Generations 150 and 350:**
   - When `completed_generations` reaches `150` and `350`, the runner drains in-flight work, selects the **top 3 distinct-code correct programs**, and allocates 20 evaluations per trigger (40 evaluations total across the run, capped at $3D$ if a program has fewer than 3 literals). Every tuned candidate is evaluated and persisted in `programs.sqlite` with `patch_type = "param_tune"`.

### 3. Key Results & Bottleneck Analysis
- **What worked:**
  - **Best overall validation score on `signal_processing` (`0.7099` val, `0.7351` train vs `0.6839` baseline):** At generation 150, tuning the 12 threshold/smoothing parameters on the top-3 filter programs improved all three (`+0.0100`, `+0.0023`, `+0.0008`), and at generation 350 improved rank #3 again (`+0.0017`), seeding the lineage that reached `0.7351` train / `0.7099` val.
  - **Direct record on `circle_packing_rect` (`1.0000` train at gen 369 via `param_tune`, `0.9898` val)** and direct gains on `prism` at both gen 150 (`+0.0011`) and gen 350 (`+0.0150`).
- **Bottleneck:**
  - **Combinatorial tasks (`cloudcast`, `prism`) have almost no continuous hyperparameters** (only 1–2 integer iteration limits), and on `circle_packing_rect` / `heilbronn_triangle` tuning constants on a program that uses internal random perturbations can overfit to the random trajectory if seeds are not fixed (`1.0000` train $\to$ `0.9898` val on `circle`).

---

## Experiment 4: Tie-Aware Parent Sampling + Code Deduplication (`tie_aware` branch)

### 1. Motivation & Hypothesis
In baseline ShinkaEvolve, `WeightedSamplingStrategy` assigns each archived program $i$ a selection weight $w_i = \sigma(\lambda (\alpha_i - \alpha_0)/\text{MAD}) \cdot \frac{1}{1 + n_i}$. When a lineage plateaus at a local ceiling, many distinct generations achieve the exact same top score (e.g., 39% of draws on `circle` and 86% on `cloudcast` in baseline came from parents tied for best). Worse, when $>50\%$ of the 40-program archive shares the same score, the median absolute deviation ($\text{MAD}$) collapses to $0$ ($\text{scale\_factor} = 10^{-6}$), turning the sigmoid into a hard step function that puts near-100% probability mass on the tied plateau clones.
- **Hypothesis:** Deduplicating the archive by normalized AST code hash and dividing each candidate parent's weight by the size of its score-tie cluster (within $10^{-6}$ relative tolerance) while computing $\alpha_0$ and $\text{MAD}$ over *unique* cluster scores will drop the share of draws wasted on tied-top parents to $<5\%$ and preserve archive diversity.

### 2. Method & Implementation (`shinka/database/tie_aware.py`, `shinka/database/parents.py`, `shinka/database/dbase.py`)
1. **Normalized AST Code Hashing (`normalized_code_hash`):**
   - Parses Python code via `ast.parse`, strips docstrings (`_StripDocstrings`), and hashes `ast.unparse(tree)`.
   - Prevents inserting identical normalized-code clones into the same island's archive (`_update_archive`), and collapses any existing code clones during parent selection while summing their `children_count`.
2. **Tie-Cluster Weight Division & Collapse-Resistant MAD (`WeightedSamplingStrategy.sample_parent`):**
   - Two scores $s_1, s_2$ are considered tied if $|s_1 - s_2| \le 10^{-6} \max(1, |s_1|, |s_2|)$.
   - Computes median $\alpha_0$ and $\text{MAD}$ over **unique tie-cluster scores** (`unique_cluster_scores`) rather than raw duplicate-inflated scores so $\text{MAD}$ never collapses when a tie cluster grows.
   - For any program in a tie cluster of size $t_{\text{count}} > 1$, aggregates `children_count` across the tie cluster and divides the unnormalized selection weight by $t_{\text{count}}^2$, plus caps same-island tied entries in the archive at 2 so plateau clones cannot evict lower-scoring distinct lineages.

### 3. Key Results & Bottleneck Analysis
- **What worked:**
  - **Target metric achieved (`<5%` tied-top draws on 4 of 5 tasks):** The share of parent draws from tied-top programs fell to **`4.0%` on `circle_packing_rect`** (22/556 draws, down from 39% in baseline), **`4.0%` on `heilbronn_triangle`** (20/503), **`1.7%` on `prism`** (9/531), and **`1.7%` on `signal_processing`** (9/526).
  - **Best overall validation score on `cloudcast` (`0.0121` val, highest across all 5 experiments)** and strong improvements over baseline on **`circle_packing_rect` (`0.9379 -> 0.9922` val)**, **`heilbronn_triangle` (`0.7015 -> 0.8300` val)**, and **`prism` (`25.3971 -> 25.6143` val)**, with $>91\%$ valid program rates on 4 of 5 tasks.
- **Bottleneck:**
  - On `signal_processing`, aggressively down-weighting score ties pushed parent selection toward lower-scoring archive programs before the top filter family was fully exploited (`0.6106` val vs `0.6839` baseline).

---

## Experiment 5: Evaluator Diagnostics + Pitfalls Ledger (`evaluator_diagnosis` branch)

### 1. Motivation & Hypothesis
By default, `evalkit.py` only shows `instance_i: ok, score=0.701` (or `50` raw instance lines on `prism`), which tells the LLM *what* score it got but gives zero structural signal about *which constraint or geometric configuration is the bottleneck*. Furthermore, because ShinkaEvolve starts each proposal from a fresh prompt (`max_patch_attempts = 1`), the model has no memory of why previous proposals crashed or failed validation, repeating the exact same errors (`NameError: process_signal`, `circles 0 and 1 overlap`, `GPU memory constraint violated`) dozens of times.
- **Hypothesis:** Exposing **~150 tokens of task-specific evaluator diagnostics** on the current parent program (e.g., the minimum-area triangle triple in Heilbronn, tight contacts & rattler circles in Circle Packing, bottleneck vs. slackest GPU in Prism, sub-metric breakdown in Signal Processing, hop/cost breakdown in Cloudcast) alongside a **never-trimmed Pitfalls Ledger of the top 5 deduplicated failure reasons** from the run will raise both the valid-program rate and the best score achieved.

### 2. Method & Implementation (`problems/*/evaluator.py`, `shinka/core/evaluator_diagnostics.py`, `shinka/core/sampler.py`)
1. **Task-Specific Evaluator Diagnostics (`problems/*/evaluator.py`):**
   - **`heilbronn_triangle`:** Reports the exact vertex indices and coordinates of the minimum-area triangle `min_tri=(i,j,k)`, the 3 smallest normalized triangle areas, and the closest point pair.
   - **`circle_packing_rect`:** Reports bounding box `w x h`, perimeter slack `2 - (w+h)`, packing density, radius range/std, tight contact count (`gap <= 1e-3`), `min_pair_gap`, and the top 3 "rattler" circles with the largest clearance to grow.
   - **`prism`:** Reports `max_kvpr` on the bottleneck GPU (`gpu_id`, model count, used/80GB, free GB, load) vs. `min_kvpr` on the slackest GPU. Across the 50 training instances, `format_compact_diagnostics` condenses the output into score quantiles (`mean, std, min, p25, median, max`) plus the 3 worst bottleneck instances and 2 best instances (~148 tokens).
   - **`cloudcast`:** Reports transfer cost (`$`), average hop count across destination partitions, unique overlay edges used, and runtime per configuration.
   - **`signal_processing`:** Reports the exact per-signal sub-metrics: composite `J`, slope changes `S` (wiggles), false reversals `R`, lag `L_rec`, tracking error `L_avg`, correlation `corr`, and `noise_red`.
2. **Never-Trimmed Top-5 Pitfalls Ledger (`build_pitfalls_ledger`):**
   - Queries all `correct = 0` programs in `programs.sqlite`, normalizes specific numbers and region names into canonical failure keys, counts occurrences, and formats the top 5 recurring failure modes (e.g., `- [65x] TypeError: process_signal() takes from 1 to 2 positional arguments but 3 were given`).
   - In `PromptSampler._assemble`, both the ~150-token current-program diagnostics and the top-5 Pitfalls Ledger are **protected across all prompt-budget degradation levels** (never dropped when history is trimmed), while verbose per-instance text feedback on prior inspiration programs is omitted to save tokens.

### 3. Key Results & Bottleneck Analysis
- **What worked:**
  - **New all-time best validation scores on `heilbronn_triangle` (`0.8831` val, up from `0.7015` baseline)** and **`prism` (`25.6653` val, up from `25.3971` baseline)**, plus **`1.0000` train (`0.9739` val) on `circle_packing_rect`**.
  - **Dramatic reduction in invalid/crashing programs:** Valid program rate jumped on `cloudcast` (`74.0% -> 90.4%`), `signal_processing` (`74.6% -> 84.4%`, with `full` rewrite validity jumping from `32%` to `80.6%` because the Pitfalls Ledger warned against breaking `process_signal`), and `prism` (`90.2% -> 92.8%`).
- **Bottleneck:**
  - On `circle_packing_rect`, seeing `"circles i and j overlap"` at the top of the Pitfalls Ledger caused the model to attempt more aggressive solver changes (`correct` rate dropped `83.8% -> 61.8%` due to 360s timeouts and tiny overlaps, though the valid ones reached `1.0000` train). On `signal_processing`, exposing raw `S` (wiggles) and `R` (false reversals) led the model to over-smooth the signal (`0.6630` val).
