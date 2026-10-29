# research/: literature review, task analysis, local findings

Background work for the AHD project, written 2026-10-17 to 2026-10-29. Start with the report; the notes behind it hold the evidence, with sources and a "what is verified" label on every claim.

## Read in this order

1. [`reports/Automated heuristic discovery methods.md`](reports/Automated%20heuristic%20discovery%20methods.md): the synthesis. What the literature (EvoX, SkyDiscover, ADRS, AlphaEvolve, ShinkaEvolve, OpenEvolve, GEPA, AdaEvolve and follow-ups) establishes, how it transfers to our regime (fixed Qwen3-Coder-30B-A3B, 500 evaluations, temperature 0.99, 16k context), eight failure modes, ten ranked simple interventions, parked complex ideas, questions for the TA, and the experiment ladder.
2. [`NOTES.md`](NOTES.md): our own local measurements: baselines of the initial programs, real token counts of prompts, findings about the shipped SkyDiscover/EvoX code, and the gemma3:4b validity experiment.
3. [`HPC_PRAGYA.md`](HPC_PRAGYA.md): how to get onto Pragya, what it has, and the setup steps.

## Evidence notes (`research_notes/Automated heuristic discovery methods/`)

| File | Covers |
|---|---|
| `evox_paper_and_code.md` | EvoX paper in full (algorithm, every experiment, case studies) and a line-by-line read of its SkyDiscover implementation: paper vs code differences, prompt sizes, retry accounting, failure modes for a 30B generator |
| `adrs_and_signal_tasks.md` | ADRS papers, prism, cloudcast, signal processing: problem structure, exact optima, simple strong algorithms, evaluator loopholes |
| `math_tasks.md` | Heilbronn triangle (n = 11) and circle packing in a rectangle (n = 21): state of the art, landscapes, recipes, validity edge cases |
| `sibling_methods.md` | What each SkyDiscover search type does, method-by-method map, evidence on parent selection, operators, context, reflection, bandits, generalization, weak generators |
| `weak_generator_and_budget.md` | Small models in evolution loops, edit formats, sampling, vLLM throughput and caveats, statistics for few seeds |

## Experiment code

- `research_notes/.../adrs_experiments/`: scripts and candidate programs for prism, cloudcast and signal processing (exact optima, filter families, exploit probes in `candidates/`).
- `research_notes/.../math_refs/`: reference SLSQP recipes for Heilbronn and circle packing with landscape experiments.
- `research_notes/.../evox_notes_sim/`: simulations that run the real SkyDiscover code on synthetic programs to measure prompt sizes and meta-level overflow (some scripts still contain absolute paths from the machine they were written on).

**Important.** The programs in `adrs_experiments/` and `math_refs/` were written by hand to measure headroom. **They must not be submitted:** leaderboard heuristics have to be generated inside a protocol-compliant run. Some `candidates/` programs are deliberate evaluator-exploit probes; do not use them for anything except understanding the evaluators.

## Caveats

- Several web pages were read through summarising tools; figures marked "as extracted" or "read off plot" should be checked against the PDFs before quoting.
- Published EvoX/AdaEvolve numbers use GPT-5 or Gemini at 100 iterations; none uses a small open model. The published prism best (30.52) exceeds the provable optimum in the paper's units and should not be treated as a target.
- A separate, more textbook-style study guide (foundations plus each paper explained from scratch, with diagrams) exists as a Claude Doc; ask Vijay to share it if you want it. The report above contains the same research in compact form.
