"""Ask/tell evolutionary search lab. The language model is an outside party (a subagent, a human, a mock).

The loop never calls a model. It writes prompts to files and reads replies from files:

  python ahd/lab/lab.py init    --task cloudcast --variant shinka_like --style full --out runs/x --max-calls 100
  python ahd/lab/lab.py propose --out runs/x --n 8     # writes runs/x/pending/<cid>.prompt.md
  ... someone writes runs/x/pending/<cid>.reply.txt for each prompt ...
  python ahd/lab/lab.py commit  --out runs/x           # parses, screens, evaluates, stores
  python ahd/lab/lab.py status  --out runs/x
  python ahd/lab/lab.py report  --out runs/x           # best program on train and val, hack audit

Budget: `issued` counts every prompt written (valid or not). propose refuses to go past --max-calls.
Frameworks (variants) and prompt styles are defined in VARIANTS and STYLES below.
"""
import argparse
import ast
import json
import math
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "problems"))
sys.path.insert(0, str(ROOT / "ahd"))
import ahd_diff as D  # noqa: E402
import evalkit as common  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Frameworks. Every field is one design choice that can be switched on its own.
#   parent:   uniform | weighted | valid_rank      how the parent is chosen
#   ops:      probabilities of diff / full / cross edits
#   n_top, n_rand: inspiration programs shown (best ones, random ones)
#   dedupe:   drop children whose AST (without docstrings) already exists
#   history:  show the outcomes of the last attempts (a memory without extra model calls)
#   stall:    when the last `stall_k` attempts did not improve, add a "pivot" note to the prompt
# ----------------------------------------------------------------------------------------------
VARIANTS = {
    "evox_like":   dict(parent="uniform",    ops=(1.0, 0.0, 0.0), n_top=2, n_rand=0, dedupe=False, history=False, stall=0),
    "shinka_like": dict(parent="weighted",   ops=(0.6, 0.3, 0.1), n_top=1, n_rand=1, dedupe=True,  history=False, stall=0),
    "valid_diff":  dict(parent="valid_rank", ops=(1.0, 0.0, 0.0), n_top=2, n_rand=1, dedupe=True,  history=False, stall=0),
    "valid_mix":   dict(parent="valid_rank", ops=(0.6, 0.3, 0.1), n_top=2, n_rand=1, dedupe=True,  history=False, stall=0),
    "memory":      dict(parent="valid_rank", ops=(0.6, 0.3, 0.1), n_top=2, n_rand=1, dedupe=True,  history=True,  stall=0),
    "memory_pivot": dict(parent="valid_rank", ops=(0.6, 0.3, 0.1), n_top=2, n_rand=1, dedupe=True, history=True,  stall=8),
}

# Prompt styles = which sections of problems/<task>/prompt.txt the model sees.
HEAD_RE = re.compile(r"^[A-Z][A-Z0-9 ,/()&_.'-]{5,}$|^[A-Z][A-Z0-9 ,/&_.'-]{5,} \(.*\)$")
STYLES = {
    "full":   lambda h: True,
    "nohint": lambda h: not h.startswith("HOW TO SEARCH"),
    "terse":  lambda h: h == "" or h.startswith(("SCORING", "KVPR AND SCORING", "COST THE", "ENVIRONMENT", "HOW TO REPLY", "THE FUNCTION", "VALIDITY")),
    "nostall": lambda h: not h.startswith("WHEN PROGRESS STALLS"),
}

BOOTSTRAP = ("NOTE: every program so far scores 0. Do not polish a failing program. Write a different, complete working "
             "solution inside the EVOLVE-BLOCK that is certain to produce a valid result, even if its score is low.")
PIVOT = ("NOTE: the last {k} attempts did not improve the best score. Your current line of ideas is not working. "
         "Do not repeat or tune it. Make a drastically different change.")
FULL_REPLY = ("HOW TO REPLY (this overrides any other instruction about reply format)\n"
              "Reply with ONE fenced python block that holds the complete new EVOLVE-BLOCK contents (everything between "
              "# EVOLVE-BLOCK-START and # EVOLVE-BLOCK-END, without those two marker lines). Keep every function the rest "
              "of the program calls. Always return a valid result. At most one short sentence after the block.")


def sections(text):
    """[(heading, body)]; the first entry has heading ''."""
    out, head, buf = [], "", []
    for line in text.splitlines():
        if HEAD_RE.match(line.strip()) and line.strip() == line:
            out.append((head, "\n".join(buf).strip("\n")))
            head, buf = line.strip(), [line]
        else:
            buf.append(line)
    out.append((head, "\n".join(buf).strip("\n")))
    return [(h, b) for h, b in out if b.strip()]


def build_system(task, style, op):
    secs = sections((ROOT / "problems" / task / "prompt.txt").read_text())
    keep = [b for h, b in secs if STYLES[style](h)]
    if op != "diff":  # replace the diff reply rules by the rewrite rules
        keep = [b for b in keep if not b.startswith("HOW TO REPLY")] + [FULL_REPLY]
    elif not any(b.startswith("HOW TO REPLY") for b in keep):  # terse styles must still keep the reply rules
        keep += [b for h, b in secs if h.startswith("HOW TO REPLY")]
    return "\n\n".join(keep)


# ----------------------------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------------------------
class Run:
    def __init__(self, out):
        self.out = Path(out)
        self.sf = self.out / "state.json"
        self.s = json.loads(self.sf.read_text()) if self.sf.exists() else None

    def save(self):
        self.sf.write_text(json.dumps(self.s, indent=1))

    def code(self, pid):
        return (self.out / "programs" / f"{pid}.py").read_text()

    def log(self, **kw):
        with open(self.out / "events.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **kw}) + "\n")


def evaluate_file(task, path, split="train"):
    """Run the task evaluator. Returns (score, feedback, error)."""
    try:
        mod = common.load_program(ROOT / "problems" / task / "evaluator.py", f"ev_{task}")
        r = mod.evaluate(str(path), split=split) if split != "train" else mod.evaluate(str(path))
        if hasattr(r, "metrics"):
            m, fb = dict(r.metrics), r.artifacts.get("feedback", "")
        else:
            m = dict(r); fb = m.pop("feedback", "")
        return float(m.get("combined_score", 0.0)), str(fb), None
    except Exception as e:  # noqa: BLE001
        return 0.0, "", f"{type(e).__name__}: {e}"[:300]


def audit(task, path):
    """True when the program uses a known evaluator exploit (see ahd/audit_hacks.py)."""
    if task not in ("signal_processing", "cloudcast"):
        return False, ""
    import audit_hacks as A
    try:
        flag, msg = (A.audit_signal if task == "signal_processing" else A.audit_cloudcast)(str(path))
    except Exception as e:  # noqa: BLE001
        return False, f"audit error {type(e).__name__}"
    return flag, msg


def strip_ast(code):
    try:
        return ast.dump(D._strip_docstrings(ast.parse(code)))
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------------------------
# init / propose / commit
# ----------------------------------------------------------------------------------------------
def cmd_init(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "programs").mkdir(exist_ok=True)
    (out / "pending").mkdir(exist_ok=True)
    seed = (ROOT / "problems" / a.task / "initial_program.py").read_text()
    (out / "programs" / "p0000.py").write_text(seed)
    score, fb, err = evaluate_file(a.task, out / "programs" / "p0000.py")
    r = Run(out)
    r.s = dict(task=a.task, variant=a.variant, style=a.style, max_calls=a.max_calls, seed=a.seed,
               issued=0, committed=0, n_prog=1, audit=not a.no_audit,
               programs=[dict(id="p0000", parent=None, score=score, feedback=fb[:1500], op="seed", children=0,
                              outcome="seed", hash=strip_ast(seed), note="")],
               pending={}, history=[], best_curve=[])
    r.save()
    r.log(ev="init", score=score, err=err)
    print(f"init {out}  seed score {score}")


def choose_parent(r, rng, V):
    progs = r.s["programs"]
    pool = [p for p in progs if p["score"] > 0] or progs
    if V["parent"] == "uniform":
        return rng.choice(progs)
    if V["parent"] == "weighted":  # Shinka: sigmoid of normalised fitness, times 1/(1+children)
        sc = sorted(p["score"] for p in progs)
        med, rng_ = sc[len(sc) // 2], (sc[-1] - sc[0]) or 1.0
        w = [1 / (1 + math.exp(-8 * (p["score"] - med) / rng_)) / (1 + p["children"]) for p in progs]
        return rng.choices(progs, weights=w)[0]
    ranked = sorted(pool, key=lambda p: -p["score"])  # valid_rank
    return rng.choices(ranked, weights=[1 / (i + 2) / (1 + p["children"] * 0.5) for i, p in enumerate(ranked)])[0]


def short(code, n=5000):
    try:
        b = code.split(D.START, 1)[1].split(D.END, 1)[0]
    except IndexError:
        b = code
    return b if len(b) <= n else b[:n] + "\n# ...(truncated)"


def cmd_propose(a):
    r = Run(a.out)
    s = r.s
    V = VARIANTS[s["variant"]]
    left = s["max_calls"] - s["issued"]
    n = min(a.n, left)
    if n <= 0:
        print("BUDGET EXHAUSTED: no prompt written"); return
    rng = random.Random(s["seed"] * 100003 + s["issued"])
    for _ in range(n):
        cid = f"c{s['issued']:04d}"
        s["issued"] += 1
        parent = choose_parent(r, rng, V)
        op = rng.choices(["diff", "full", "cross"], weights=V["ops"])[0]
        progs = s["programs"]
        others = [p for p in progs if p["id"] != parent["id"] and p["score"] > 0]
        top = sorted(others, key=lambda p: -p["score"])[:V["n_top"]]
        rest = [p for p in others if p not in top]
        rnd = rng.sample(rest, min(V["n_rand"], len(rest)))
        insp = top + rnd
        if op == "cross" and not insp:
            op = "diff"
        pcode = r.code(parent["id"])
        u = [f"CURRENT PROGRAM (score {parent['score']:.6g}):\n```python\n{pcode}\n```"]
        if parent["feedback"]:
            u.append("EVALUATOR FEEDBACK ON THE CURRENT PROGRAM:\n" + parent["feedback"][:1500])
        if insp:
            u.append("OTHER PROGRAMS (EVOLVE-BLOCK only) for ideas:\n" + "\n".join(
                f"--- score {p['score']:.6g}\n```python\n{short(r.code(p['id']))}\n```" for p in insp))
        if V["history"] and s["history"]:
            u.append("WHAT RECENT ATTEMPTS DID (newest last):\n" + "\n".join(s["history"][-8:]))
        best = max(p["score"] for p in progs)
        if best <= 0:
            u.append(BOOTSTRAP)
        elif V["stall"] and len(s["best_curve"]) > V["stall"] and s["best_curve"][-1] <= s["best_curve"][-1 - V["stall"]]:
            u.append(PIVOT.format(k=V["stall"]))
        if op == "cross":
            u.append("Combine the strongest ideas of the OTHER PROGRAMS into the current program, then reply as instructed.")
        u.append("Improve the current program. " + ("Reply in the SEARCH/REPLACE format." if op != "full" else "Reply with the full EVOLVE-BLOCK."))
        text = "=== SYSTEM ===\n" + build_system(s["task"], s["style"], op) + "\n\n=== USER ===\n" + "\n\n".join(u) + "\n"
        (r.out / "pending" / f"{cid}.prompt.md").write_text(text)
        s["pending"][cid] = dict(parent=parent["id"], op=op, insp=[p["id"] for p in insp], chars=len(text))
        r.log(ev="propose", cid=cid, parent=parent["id"], op=op, chars=len(text))
    r.save()
    print(f"wrote {n} prompts, issued {s['issued']}/{s['max_calls']}")


def apply_reply(parent_code, reply, op):
    if op == "full":
        child, why = D.splice_rewrite(parent_code, reply)
        return child, why
    child, info = D.apply_diff(parent_code, reply, "tolerant")
    if child is None:  # a model that gave a fenced rewrite instead of blocks still gets a chance
        child, why = D.splice_rewrite(parent_code, reply)
        return child, ("rewrite_fallback" if child else "no_blocks_applied")
    return child, "ok"


def cmd_commit(a):
    r = Run(a.out)
    s = r.s
    done = 0
    for cid in sorted(s["pending"]):
        rf = r.out / "pending" / f"{cid}.reply.txt"
        if not rf.exists():
            continue
        meta = s["pending"].pop(cid)
        reply = rf.read_text()
        parent = next(p for p in s["programs"] if p["id"] == meta["parent"])
        parent["children"] += 1
        pcode = r.code(parent["id"])
        child, why = apply_reply(pcode, reply, meta["op"])
        outcome, score, fb, note = why, 0.0, "", ""
        tail = reply.split(">>>>>>> REPLACE")[-1].strip().split("\n")[0][:140] if ">>>>>>> REPLACE" in reply else reply.strip().split("\n")[0][:140]
        h = None
        if child is not None:
            sc = D.screen_child(pcode, child)
            h = strip_ast(child)
            if sc != "ok":
                outcome, child = sc, None
            elif VARIANTS[s["variant"]]["dedupe"] and h in {p["hash"] for p in s["programs"]}:
                outcome, child = "duplicate", None
        if child is not None:
            pid = f"p{s['n_prog']:04d}"
            path = r.out / "programs" / f"{pid}.py"
            path.write_text(child)
            score, fb, err = evaluate_file(s["task"], path)
            outcome = "error" if err else ("zero" if score <= 0 else "ok")
            if s["audit"] and score > 0:
                flag, msg = audit(s["task"], path)
                if flag:
                    outcome, note, score = "hack", msg, 0.0
            s["n_prog"] += 1
            s["programs"].append(dict(id=pid, parent=parent["id"], score=score, feedback=fb[:1500], op=meta["op"], children=0,
                                      outcome=outcome, hash=h, note=note))
        d = score - parent["score"]
        s["history"].append(f"- [{meta['op']}] {tail or '(no explanation)'} -> {outcome}" +
                            (f", score {score:.6g} ({'+' if d >= 0 else ''}{d:.3g} vs parent)" if child is not None else ""))
        s["committed"] += 1
        s["best_curve"].append(max(p["score"] for p in s["programs"]))
        r.log(ev="commit", cid=cid, parent=parent["id"], op=meta["op"], outcome=outcome, score=score, note=note)
        done += 1
    r.save()
    print(f"committed {done}, best {s['best_curve'][-1] if s['best_curve'] else None}, pending {len(s['pending'])}")


def cmd_status(a):
    r = Run(a.out)
    s = r.s
    from collections import Counter
    c = Counter(p["outcome"] for p in s["programs"])
    chars = sum(m["chars"] for m in s["pending"].values())
    best = max(p["score"] for p in s["programs"])
    print(f"{s['task']} {s['variant']}/{s['style']}  issued {s['issued']}/{s['max_calls']}  committed {s['committed']}  "
          f"pending {len(s['pending'])}  best {best:.6g}  seed {s['programs'][0]['score']:.6g}")
    print("outcomes of evaluated/screened programs:", dict(c))


def cmd_report(a):
    r = Run(a.out)
    s = r.s
    top = sorted(s["programs"], key=lambda p: -p["score"])[: a.top_k]
    res = []
    for p in top:
        path = r.out / "programs" / f"{p['id']}.py"
        v, _, err = evaluate_file(s["task"], path, "val")
        flag, msg = audit(s["task"], path) if p["id"] != "p0000" else (False, "")
        res.append(dict(id=p["id"], train=p["score"], val=v, hack=flag, audit=msg, err=err))
    ok = [x for x in res if not x["hack"]]
    pick = max(ok, key=lambda x: x["val"]) if ok else None
    out = dict(task=s["task"], variant=s["variant"], style=s["style"], issued=s["issued"], seed_train=s["programs"][0]["score"],
               top=res, picked=pick)
    (r.out / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--task", required=True); p.add_argument("--variant", choices=list(VARIANTS), required=True)
    p.add_argument("--style", choices=list(STYLES), default="full"); p.add_argument("--out", required=True)
    p.add_argument("--max-calls", type=int, default=100); p.add_argument("--seed", type=int, default=0); p.add_argument("--no-audit", action="store_true")
    p = sub.add_parser("propose"); p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=8)
    for c in ("commit", "status"):
        p = sub.add_parser(c); p.add_argument("--out", required=True)
    p = sub.add_parser("report"); p.add_argument("--out", required=True); p.add_argument("--top-k", type=int, default=5)
    a = ap.parse_args()
    {"init": cmd_init, "propose": cmd_propose, "commit": cmd_commit, "status": cmd_status, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
