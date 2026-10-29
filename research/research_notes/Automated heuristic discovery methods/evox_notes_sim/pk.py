import os
os.environ.setdefault("OPENAI_API_KEY","dummy")
from skydiscover.optimize.search.evox.utils.variation_operator_generator import get_available_packages, _build_operator_prompt
from pathlib import Path
P = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems")
for t in ["prism","circle_packing_rect"]:
    print(t, get_available_packages(problem_dir=P/t))
import yaml
c = yaml.safe_load((P/"circle_packing_rect"/"config.yaml").read_text())
ev = (P/"circle_packing_rect"/"evaluator.py").read_text()
u = _build_operator_prompt(c["prompt"]["system_message"], ev, P/"circle_packing_rect")
print("operator-gen user prompt chars", len(u), "; system COMBINED chars 14296")
