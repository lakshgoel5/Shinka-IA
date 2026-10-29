"""Tests for ahd_diff (screens). Run: python ahd/test_ahd_diff.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ahd_diff as D

ROOT = Path(__file__).resolve().parent.parent
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    fails += 0 if cond else 1


# every shipped seed must have no undefined names (otherwise the screen would reject valid children)
for t in ["prism", "cloudcast", "signal_processing", "heilbronn_triangle", "circle_packing_rect"]:
    src = (ROOT / "problems" / t / "initial_program.py").read_text()
    check(f"seed {t}: no undefined names", D.undefined_names(src) == set())

parent = (ROOT / "problems/heilbronn_triangle/initial_program.py").read_text()
bare = parent.replace("points = np.zeros((n, 2))", "points = np.zeros((n, 2)) + sqrt(3)")
check("bare sqrt is flagged", D.undefined_names(bare) == {"sqrt"})
check("screen: bare sqrt -> undef", D.screen_child(parent, bare) == "undef")
orphan = parent.replace("return points", "return repair(points)")
check("orphaned helper call flagged", D.undefined_names(orphan) == {"repair"})
ok = parent.replace("return points", "def repair(p):\n        return p\n    return repair(points)")
check("helper defined in same child is fine", D.undefined_names(ok) == set())
imp = parent.replace("import numpy as np", "import numpy as np\nfrom math import sqrt").replace("np.zeros((n, 2))", "np.zeros((n, 2)) + sqrt(3)")
check("import adds the name", D.undefined_names(imp) == set())
loc = parent.replace("return points", "q = [i for i in range(3)]\n    for k in q:\n        pass\n    return points")
check("locals / comprehension vars are not flagged", D.undefined_names(loc) == set())
check("parent that already had the problem is not blamed", D.screen_child(bare, bare.replace("+ sqrt(3)", "+ sqrt(4)")) == "ok")
check("syntax error -> syntax", D.screen_child(parent, parent + "\nx = (") == "syntax")
check("identical -> noop", D.screen_child(parent, parent) == "noop")
print("failed:", fails)
sys.exit(1 if fails else 0)
