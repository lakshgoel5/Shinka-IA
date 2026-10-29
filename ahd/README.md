# ahd/: opt-in harness features around SkyDiscover/EvoX

`run_skydiscover.py --arm <name>` installs `ahd_patches.py` (monkeypatches, nothing in `skydiscover/` is edited). `--arm stock` installs nothing and is the unmodified baseline. The same code runs on every task; only `problems/<task>/prompt.txt` differs.

| Arm | Switches on |
|---|---|
| `stock` | nothing |
| `safe` | screens (syntax, no-op, stub, undefined name), token budget 8250, logging |
| `valid` | `safe` + valid-only parents/context + bootstrap note |
| `valid_nometa` | `valid` with EvoX strategy evolution off (`switch_interval` = 100000) |
| `valid_stag` | `valid` + scale-free stagnation test (`min(0.01, 0.001 * best)`) |

Extra switches: `--env AHD_X=val` (repeatable), `--switch-interval N`, `--max-evals N`. Logs go to `<output>/ahd_logs/` (`events.jsonl`, `replay.jsonl` with the raw parent and response of every attempt).

Other files: `ahd_diff.py` (matcher, screens, undefined-name check; tests: `python ahd/test_ahd_diff.py`), `select_on_val.py` (score the top-k train programs of a run on the validation split and write the submission), `mock_llm.py` (fake OpenAI server for plumbing tests only).

Pick the submission after a run:
`python ahd/select_on_val.py --run outputs/evox/<run> --problem problems/<task> --top-k 20 --out <kerberos>_heuristic.py`
