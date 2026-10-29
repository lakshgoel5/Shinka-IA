import os
os.environ.setdefault("OPENAI_API_KEY", "dummy")
from pathlib import Path
from skydiscover.optimize.config import load_config
from skydiscover.optimize.context_builder.default import DefaultContextBuilder
from skydiscover.optimize.search.base_database import Program
P = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems")
cfg = load_config(str(P/"heilbronn_triangle"/"config.yaml")); cfg.language="python"
cb = DefaultContextBuilder(cfg)
init = "def f():\n    return 1\n"
par = Program(id="a", solution=init, metrics={"combined_score":0.41,"n_instances":1.0,"n_failed":0.0,"n_timeout":0.0}, artifacts={"feedback":"Per-instance results:\nheilbronn n=11: ok, score=0.41"})
ctx = Program(id="b", solution=init, metrics={"combined_score":0.30,"n_instances":1.0,"n_failed":0.0,"n_timeout":0.0})
prev = Program(id="c", solution=init, metrics={"combined_score":0.35,"n_instances":1.0,"n_failed":0.0,"n_timeout":0.0}, metadata={"changes":"Change 1: Modified function `f` (1->2 lines)","parent_metrics":{"combined_score":0.2}})
p = cb.build_prompt(current_program={"<<LABEL TEXT (DIVERGE/REFINE operator) INSERTED HERE>>": par}, context={"program_metrics": par.metrics, "other_context_programs": {"": [ctx]}, "previous_programs":[prev], "db_stats":{}})
print("=== SYSTEM ===\n"+p["system"][:300]+"...\n=== USER ===\n"+p["user"])
