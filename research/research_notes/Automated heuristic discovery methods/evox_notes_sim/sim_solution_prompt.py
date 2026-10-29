"""Measure the size of the solution-LLM prompt EvoX/SkyDiscover would build, per task."""
import os, sys, yaml
os.environ.setdefault("OPENAI_API_KEY", "dummy")
from pathlib import Path
from skydiscover.optimize.config import load_config
from skydiscover.optimize.context_builder.default import DefaultContextBuilder
from skydiscover.optimize.search.base_database import Program
from skydiscover.optimize.search.evox.utils.template import DIVERGE_TEMPLATE, REFINE_TEMPLATE, DEFAULT_DIVERGE_TEMPLATE

P = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems")
EX_DIV = "EXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):\n" + "\n".join(
    "- **Category %d**: technique A <-> technique B <-> technique C, e.g. scipy.optimize: minimize(method='SLSQP') <-> differential_evolution <-> basinhopping" % i for i in range(1, 6))
DIV = DIVERGE_TEMPLATE.replace("{GENERATED_EXAMPLES}", EX_DIV)
REF = REFINE_TEMPLATE.replace("{GENERATED_EXAMPLES}", EX_DIV)
print("DIVERGE label chars (with ~5 example bullets):", len(DIV), " REFINE:", len(REF), " DEFAULT_DIVERGE:", len(DEFAULT_DIVERGE_TEMPLATE))

def tok(n, cpt): return int(n / cpt)
rows = []
for task in ["prism", "cloudcast", "signal_processing", "heilbronn_triangle", "circle_packing_rect"]:
    cfg = load_config(str(P / task / "config.yaml"))
    cfg.language = "python"
    cb = DefaultContextBuilder(cfg)
    init = (P / task / "initial_program.py").read_text()
    m = {"combined_score": 0.5123, "n_instances": 50.0, "n_failed": 0.0, "n_timeout": 0.0}
    art = {"feedback": "Per-instance results:\n" + "\n".join(f"instance {i}: ok, score=0.0{i:02d}" for i in range(50 if task=='prism' else 5))}
    def mk(i, extra=""):
        return Program(id=f"p{i}", solution=init + extra, metrics=dict(m), artifacts=art if i == 0 else {}, metadata={"changes": "Change 1: Modified function `foo` (3->7 lines)"})
    parent = mk(0)
    out = {}
    for label_name, label in [("none", ""), ("diverge", DIV)]:
        for nctx in [0, 4]:
            ctx = {"": [mk(i + 1) for i in range(nctx)]} if nctx else {}
            prev = [mk(10 + i) for i in range(3)]
            prompt = cb.build_prompt(current_program={label: parent}, context={
                "program_metrics": parent.metrics, "other_context_programs": ctx,
                "previous_programs": prev, "db_stats": {}})
            out[(label_name, nctx)] = len(prompt["system"]) + len(prompt["user"])
    base_sys = len(cb._get_system_message())
    rows.append((task, len(init), base_sys, out))
    print(f"{task:22s} init_prog={len(init):5d} chars  sysmsg={base_sys:5d}  prompt chars: "
          + "  ".join(f"[{k[0]},ctx={k[1]}]={v}" for k, v in out.items()))
print()
print("Estimated input tokens (chars/3.5 optimistic, chars/3.0 pessimistic); budget = 16384-8000 = 8384")
for task, L, S, out in rows:
    for k, v in out.items():
        print(f"{task:22s} {k[0]:8s} ctx={k[1]}: {v:6d} chars ~ {tok(v,3.5):5d}-{tok(v,3.0):5d} tok  {'OVER' if tok(v,3.5)>8384 else ('risk' if tok(v,3.0)>8384 else 'ok')}")
# Per-extra-program cost
