"""Offline replay of logged (parent, raw LLM response) pairs through alternative diff matchers.

Exactly paired comparison, zero extra LLM calls. Each recovered child is scored with the REAL task
evaluator (train split), so "recovered" is reported together with "valid" and "better than parent".

  python replay_diffs.py --replay <run>/ahd_logs/replay.jsonl --problem problems/prism

Arms: shipped (exact whole-line, partial ok), tolerant, tolerant+fuzzy, tolerant_atomic, and each of
these followed by the pre-evaluation screen (syntax / no-op). Caveat: in a real run a failed attempt
triggers a retry with error feedback; replay measures only first-attempt recovery of raw responses.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ahd_diff as D  # noqa: E402


def load_evaluator(problem: Path):
    sys.path.insert(0, str(problem.parent))
    spec = importlib.util.spec_from_file_location(f"eval_{problem.name}", problem / "evaluator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Scorer:
    def __init__(self, ev, split="train"):
        self.ev, self.split, self.cache = ev, split, {}

    def __call__(self, code):
        h = hashlib.md5(code.encode()).hexdigest()
        if h not in self.cache:
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "prog.py"
                f.write_text(code)
                r = self.ev.evaluate(str(f), split=self.split)
            m = dict(r.metrics) if hasattr(r, "metrics") else dict(r)
            self.cache[h] = (float(m["combined_score"]), float(m.get("n_failed", 0)), float(m.get("n_instances", 1)))
        return self.cache[h]


ARMS = [  # (name, matcher kwargs, use_screen, rewrite_fallback)
    ("shipped (exact)", dict(mode="exact"), False, False),
    ("tolerant", dict(mode="tolerant"), False, False),
    ("tolerant+fuzzy", dict(mode="tolerant", fuzzy=True), False, False),
    ("tolerant_atomic", dict(mode="tolerant_atomic"), False, False),
    ("shipped + screen", dict(mode="exact"), True, False),
    ("tolerant + screen", dict(mode="tolerant"), True, False),
    ("shipped + rewrite", dict(mode="exact"), False, True),
    ("tolerant+rewrite+screen", dict(mode="tolerant"), True, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--problem", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.replay)]
    rows = [r for r in rows if r["kind"] == "solution"]
    score = Scorer(load_evaluator(Path(a.problem).resolve()))
    n = len(rows)
    print(f"{n} logged solution attempts (raw responses with their parents)\n")
    hdr = f"{'arm':<24}{'blocks?':>8}{'applied':>8}{'screen-ok':>10}{'valid':>6}{'>parent':>8}{'=parent':>8}{'syntax':>7}{'noop':>5}  mean dScore(valid)"
    print(hdr)
    summary = {}
    for name, kw, use_screen, rewrite in ARMS:
        c = Counter()
        deltas = []
        for r in rows:
            blocks = D.extract_blocks(r["response"], tolerant=(kw["mode"] != "exact"))
            child = None
            if blocks:
                c["blocks"] += 1
                child, info = D.apply_diff(r["parent"], r["response"], **kw)
            if child is None and rewrite:
                child, _why = D.splice_rewrite(r["parent"], r["response"])
                if child is not None:
                    c["spliced"] += 1
            if child is None:
                continue
            c["applied"] += 1
            sc = D.screen_child(r["parent"], child)
            if sc == "syntax":
                c["syntax"] += 1
            elif sc in ("noop", "noop_ast"):
                c["noop"] += 1
            if use_screen and sc != "ok":
                continue
            c["screen_ok"] += 1
            s, nf, ni = score(child)
            ps, _, _ = score(r["parent"])
            if nf == 0 and s > 0:
                c["valid"] += 1
                deltas.append(s - ps)
                c["better"] += s > ps + 1e-9
                c["equal"] += abs(s - ps) <= 1e-9
        md = sum(deltas) / len(deltas) if deltas else float("nan")
        print(f"{name:<24}{c['blocks']:>8}{c['applied']:>8}{c['screen_ok']:>10}{c['valid']:>6}{c['better']:>8}{c['equal']:>8}{c['syntax']:>7}{c['noop']:>5}  {md:+.4f}   (spliced rewrites: {c['spliced']})")
        summary[name] = dict(c, mean_delta_valid=md)
    if a.out:
        Path(a.out).write_text(json.dumps({"n_attempts": n, "arms": summary}, indent=2))


if __name__ == "__main__":
    main()
