"""Pick the submission from a finished run: score logged programs on the VALIDATION split.

The assignment says: log every generated program with its train score, then use that
log to score programs on the validation set and submit the best one. This does that,
without editing any program (submissions must come straight from a protocol-compliant run).

  python select_on_val.py --run <run_output_dir> --problem <problems/prism> \
         [--top-k 20] [--out <kerberos>_heuristic.py]

--run may be a SkyDiscover output dir (uses its latest checkpoint) or a checkpoint dir.
Only the top-k programs by TRAIN score are scored on validation (all, if k<=0); this keeps
the selection cheap while still letting val overrule train. Results go to <run>/val_selection.json.
"""
import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def latest_checkpoint(run: Path) -> Path:
    if (run / "programs").is_dir():
        return run
    cks = sorted((run / "checkpoints").glob("checkpoint_*"), key=lambda p: int(p.name.split("_")[1]))
    if not cks:
        raise SystemExit(f"no checkpoints under {run}")
    return cks[-1]


def load_evaluator(problem: Path):
    sys.path.insert(0, str(problem.parent))
    spec = importlib.util.spec_from_file_location(f"eval_{problem.name}", problem / "evaluator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics_of(res):
    return dict(res.metrics) if hasattr(res, "metrics") else dict(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--problem", required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out", default=None, help="write the chosen program here (e.g. <kerberos>_heuristic.py)")
    a = ap.parse_args()

    run, problem = Path(a.run).resolve(), Path(a.problem).resolve()
    ck = latest_checkpoint(run)
    progs = [json.loads(p.read_text()) for p in (ck / "programs").glob("*.json")]
    for p in progs:
        p["train"] = float(p.get("metrics", {}).get("combined_score", 0.0))
    progs.sort(key=lambda p: -p["train"])
    cand = progs if a.top_k <= 0 else progs[: a.top_k]
    ev = load_evaluator(problem)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        for p in cand:
            f = Path(td) / f"{p['id']}.py"
            f.write_text(p["solution"])
            m = metrics_of(ev.evaluate(str(f), split="val"))
            rows.append({"id": p["id"], "iteration_found": p.get("iteration_found"),
                         "train": p["train"], "val": float(m["combined_score"]),
                         "val_n_failed": m.get("n_failed"), "val_n_timeout": m.get("n_timeout")})
    rows.sort(key=lambda r: (-r["val"], -r["train"]))
    best = rows[0]
    summary = {"checkpoint": str(ck), "n_logged": len(progs), "n_scored_on_val": len(rows),
               "chosen": best, "ranking": rows}
    (run / "val_selection.json").write_text(json.dumps(summary, indent=2))
    print(f"checkpoint {ck.name}: {len(progs)} logged programs, {len(rows)} scored on val")
    print("rank  train      val        iter  id")
    for i, r in enumerate(rows[:10]):
        print(f"{i+1:>4}  {r['train']:<9.4f}  {r['val']:<9.4f}  {str(r['iteration_found']):>4}  {r['id'][:8]}")
    if a.out:
        sol = next(p for p in progs if p["id"] == best["id"])["solution"]
        Path(a.out).write_text(sol)
        print(f"wrote {a.out} (program {best['id'][:8]}, val={best['val']:.4f})")


if __name__ == "__main__":
    main()
