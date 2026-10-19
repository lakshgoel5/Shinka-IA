# COL870 project
Automatic Heuristic Discovery

### Authors
- Laksh Goel (2023CS10848)
- Arnav Raj
- Vijay Balaji

## Problems

```
problems/<name>/
  prompt.txt           default system message (you may replace it)
  initial_program.py   the fixed starting point
  data/                train and validation instances (none for the two math problems)
  data.py              reads the data:  python problems/<name>/data.py val
  evaluator.py         scores a program: evaluate(program_path, split="train"|"val")
  config.yaml          SkyDiscover config: prompt.txt + the fixed generator and budget
problems/evalkit.py    shared by the evaluators (per-instance time limits, scoring)
```

Problems: `prism`, `cloudcast`, `signal_processing`, `heilbronn_triangle`, `circle_packing_rect`.

## Setup

```bash
pip install -r requirements.txt
```

## Evaluate a program

```bash
python problems/prism/evaluator.py problems/prism/initial_program.py              # training split
python problems/prism/evaluator.py problems/prism/initial_program.py --split val  # validation split
```

Each instance runs in its own process with a time limit; a timeout, crash or infeasible output scores 0 on that instance, and the score is the mean over instances. This is the same metric the leaderboard uses on the hidden test set. Search only on the training split; use the validation split to pick what you submit.

The evaluators, problem definitions, initial programs and prompts are adapted from SkyDiscover (Apache-2.0, see `LICENSE-SKYDISCOVER`).
