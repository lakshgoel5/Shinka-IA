math_refs/  --  REFERENCE ONLY, NOT FOR LEADERBOARD SUBMISSION
=============================================================
These scripts were written by hand (by the research assistant) to measure what simple optimisation
recipes reach on the two COL8385 single-instance math tasks (heilbronn_triangle n=11, circle_packing_rect n=21).
The leaderboard requires heuristics that were machine-generated inside the evolutionary run, so none of
this code (or the coordinates it finds) may be submitted. Use it to understand the landscape and edge cases.

Files
  heilbronn_ref.py        full reference: epigraph SLSQP, random/symmetric multistart, basin hopping, iterated symmetric hopping (default)
  heilbronn_min.py        65-line version with numerical Jacobians (what a small LLM could plausibly write)
  circle_packing_ref.py   full reference: SLSQP + LP radii finish, random/rows/symmetric starts, hopping, iterated symmetric hopping (default)
  circle_packing_min.py   60-line version with numerical Jacobians
  naive_baselines.py      random search / hill climb / annealing for Heilbronn (first-generation style programs)
  experiments/            drivers used for the tables, landscape scans, and evaluator edge-case probes (experiments/edge_cases)
  results_summary.txt     machine-generated tables (score vs restarts and wall time) behind math_tasks.md

Run through the course evaluator (from starter_kit/col8385_project; PYTHONDONTWRITEBYTECODE=1 avoids writing .pyc into starter_kit):
  HB_BUDGET=30 python problems/heilbronn_triangle/evaluator.py <abs path>/math_refs/heilbronn_ref.py
  CP_BUDGET=90 python problems/circle_packing_rect/evaluator.py <abs path>/math_refs/circle_packing_ref.py
  MIN_GUARD=60 python problems/heilbronn_triangle/evaluator.py <abs path>/math_refs/heilbronn_min.py
Environment knobs: HB_* / CP_* / MIN_* (budget seconds, seed, mode); defaults are the recommended recipe (mode symhop).
The starter_kit directory was never modified.
