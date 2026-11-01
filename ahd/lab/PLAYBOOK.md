# Lab playbook (for a cloud session)

Goal: compare search frameworks and prompt styles cheaply. The language model is a Haiku subagent.
Nothing here runs on Qwen. Use it to learn what works, then repeat the best arms on Qwen at Pragya.

## Rules
1. Never exceed the call budget. Every prompt written by `propose` is one call, valid or not.
2. Every LLM call is one `Agent` call with `model: "haiku"`. No other model writes candidate programs.
3. The subagent may only read its prompt file and write its reply file. No code, no other files.
4. Do not pass credentials to anything. Nothing here needs a key.
5. Hacked programs (signal lookahead, cloudcast edge-cost tampering) are scored 0 by the lab. Keep them in the log.

## Step 0: calibrate the cost (do this first, 20 calls)
1. Check usage before: `get_usage` (session credits used).
2. Run ONE run of 20 calls (see the loop below). Check usage after.
3. cost_per_call = (after - before) / 20. Write it into `runs/CALIBRATION.txt`.
4. Total calls allowed = floor(0.80 * remaining_credit / cost_per_call). Write it into the same file.
   Keep 20% for analysis. Stop when the number is reached, even if runs are unfinished.

## The loop (one run)
```
python ahd/lab/lab.py init --task T --variant V --style S --out runs/T__V__S --max-calls N
repeat until propose says BUDGET EXHAUSTED:
  python ahd/lab/lab.py propose --out runs/T__V__S --n 8
  for each runs/T__V__S/pending/*.prompt.md without a .reply.txt, in ONE message, call Agent (model haiku):
     "Read <prompt path>. It is a task for a language model. Do exactly what it says. Write only your reply
      to <reply path> and nothing else. Do not run code. Do not read other files."
  python ahd/lab/lab.py commit --out runs/T__V__S
python ahd/lab/lab.py report --out runs/T__V__S
```
Eight calls per round give eight parallel children from the same snapshot. Keep n <= 8.
Many runs can share one round: put the Agent calls of several runs in the same message.

## Experiment matrix
Frameworks (VARIANTS in lab.py): evox_like, shinka_like, valid_diff, valid_mix, memory, memory_pivot.
Styles (STYLES): full, nohint, terse. (nostall is available too.)

Stage A, screening: 3 tasks (cloudcast, signal_processing, circle_packing_rect), 6 frameworks, style full,
60 calls each = 18 runs. Then pick the 2 best frameworks per task.
Stage B, prompts: those frameworks with nohint and terse = 12 runs, 60 calls each.
Stage C, repeat: the best 3 configurations again with seeds 1 and 2 (`--seed`), 100 calls each.
Scale N down if the budget from Step 0 is smaller. Always finish A before B.

## After the runs
`python ahd/lab/lab.py report` writes report.json (train, val, hack flag per top program).
Ask an Opus subagent (`model: "opus"`) to read the report.json files and events.jsonl and explain why arms differ:
which operators produced the gains, how many calls were wasted (outcome counts), where progress stalled.
Compare means over seeds, not single runs. One seed is noise.
