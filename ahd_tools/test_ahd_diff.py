"""Unit tests for ahd_diff.py. Run: .venv/bin/python ahd_tools/test_ahd_diff.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ahd_diff as D

ROOT = Path(__file__).resolve().parent.parent
_PRISM = next(c for c in (ROOT / "problems/prism/initial_program.py",
                          ROOT / "starter_kit/col8385_project/problems/prism/initial_program.py") if c.exists())
PARENT = _PRISM.read_text()
I4 = " " * 4
OLD = I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)"
NEW = I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo) * m.model_size, reverse=True)"


def blk(s, r, open_="<<<<<<< SEARCH", mid="=======", close=">>>>>>> REPLACE"):
    return f"{open_}\n{s}\n{mid}\n{r}\n{close}"


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        check.failed += 1


check.failed = 0

# 1 exact
new, info = D.apply_diff(PARENT, blk(OLD, NEW), "tolerant")
check("exact block applies at L0", new is not None and info["levels"] == ["L0"] and NEW in new)

# 2 shipped behaviour rejects dedented search
dedent = OLD.lstrip()
new, info = D.apply_diff(PARENT, blk(dedent, NEW.lstrip()), "exact")
check("shipped matcher rejects missing indentation", new is None)

# 3 tolerant accepts + re-indents
new, info = D.apply_diff(PARENT, blk(dedent, NEW.lstrip()), "tolerant")
check("tolerant L2 accepts missing indentation", new is not None and info["levels"] == ["L2"])
check("re-indented replacement is identical to exact result",
      new == D.apply_diff(PARENT, blk(OLD, NEW), "exact")[0])
compile(new, "x", "exec")

# 4 over-indented by 4
new, info = D.apply_diff(PARENT, blk(" " * 4 + OLD, " " * 4 + NEW), "tolerant")
check("over-indented block accepted and de-indented",
      new is not None and new == D.apply_diff(PARENT, blk(OLD, NEW), "exact")[0])

# 5 trailing whitespace
L_A = I4 + "placement = {gpu_id: [] for gpu_id in range(gpu_num)}"
L_B = I4 + "shared_kv = [GPU_MEM_SIZE for _ in range(gpu_num)]  # remaining memory per GPU"
new, info = D.apply_diff(PARENT, blk(L_A + "   \n" + L_B, L_A + "\n" + L_B + "\n" + I4 + "pass"), "tolerant")
check("trailing whitespace on a middle line tolerated (L1)", new is not None and info["levels"] == ["L1"])
check("shipped matcher rejects it", D.apply_diff(PARENT, blk(L_A + "   \n" + L_B, L_A + "\n" + L_B), "exact")[0] is None)

# 6 marker variants and fences
variant = blk("```python\n" + OLD + "\n```", NEW, open_="<<<<<< SEARCH ", mid="=====", close=">>>>>> REPLACE")
new, info = D.apply_diff(PARENT, variant, "tolerant")
check("marker length variants + fences", new is not None and NEW in new)
check("shipped matcher rejects marker variants", D.apply_diff(PARENT, variant, "exact")[0] is None)

# 7 fuzzy: one wrong identifier
fz = I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo_x), reverse=True)"
check("fuzzy off rejects typo'd search", D.apply_diff(PARENT, blk(fz, NEW), "tolerant")[0] is None)
new, info = D.apply_diff(PARENT, blk(fz, NEW), "tolerant", fuzzy=True, fuzzy_thr=0.9)
check("fuzzy on accepts typo'd single line", new is not None and info["levels"] == ["L3"])

# 8 unrelated search
check("unrelated search rejected", D.apply_diff(PARENT, blk("x = 1\ny = 2", "z = 3"), "tolerant", fuzzy=True)[0] is None)

# 9 two blocks, second fails: partial vs atomic
two = blk(OLD, NEW) + "\n\n" + blk("nonsense line here", "pass")
check("partial application allowed in tolerant", D.apply_diff(PARENT, two, "tolerant")[0] is not None)
check("atomic rejects when any block fails", D.apply_diff(PARENT, two, "tolerant_atomic")[0] is None)
check("shipped applies partially", D.apply_diff(PARENT, two, "exact")[0] is not None)

# 10 ambiguity rejected at L2
dup_parent = "def f():\n    x = 1\n    return x\n\ndef g():\n        x = 1\n        return x\n"
amb = blk("x = 1\nreturn x", "x = 2\nreturn x")
check("ambiguous indentation-insensitive match rejected", D.apply_diff(dup_parent, amb, "tolerant")[0] is None)

# 11 no-op diff
check("search == replace yields no change -> None", D.apply_diff(PARENT, blk(OLD, OLD), "tolerant")[0] is None)

# 12 screens
check("screen ok", D.screen_child(PARENT, D.apply_diff(PARENT, blk(OLD, NEW), "tolerant")[0]) == "ok")
check("screen syntax", D.screen_child(PARENT, PARENT + "\nx = (\n") == "syntax")
check("screen noop", D.screen_child(PARENT, PARENT) == "noop")
check("screen comment-only change is noop_ast", D.screen_child(PARENT, PARENT.replace("# 3)", "# three)")) == "noop_ast")

# 13 rewrite fallback
resp = "```python\n    # EVOLVE-BLOCK-START\n    def compute_model_placement(gpu_num, models):\n        return {g: [] for g in range(gpu_num)}\n```"
child, why = D.splice_rewrite(PARENT, resp)
check("rewrite splice accepts block that keeps the definition", child is not None and "GPU_MEM_SIZE = 80" in child and D.screen_child(PARENT, child) == "ok")
check("splice keeps code outside EVOLVE markers", child.split("# EVOLVE-BLOCK-END")[1] == PARENT.split("# EVOLVE-BLOCK-END")[1])
resp2 = "```python\ndef helper():\n    return 1\n```"
check("rewrite that drops the required function is rejected", D.splice_rewrite(PARENT, resp2)[0] is None)
check("rewrite with syntax error is rejected", D.splice_rewrite(PARENT, "```python\ndef compute_model_placement(:\n```")[0] is None)
check("no fence -> nothing to splice", D.splice_rewrite(PARENT, "just prose")[0] is None)
check("parent without markers -> refuse", D.splice_rewrite("def f():\n    pass\n", resp)[0] is None)

# 14 docstring-only edit and stubs
doc_only = PARENT.replace("Compute a model placement that minimizes the maximum KVPR across all GPUs.", "Place models on GPUs.")
check("docstring-only change is a semantic no-op", D.screen_child(PARENT, doc_only) == "noop_ast")
stub = "GPU_MEM_SIZE = 80\n# EVOLVE-BLOCK-START\ndef compute_model_placement(gpu_num, models):\n    \"\"\"doc\"\"\"\n# EVOLVE-BLOCK-END\n"
check("function reduced to a docstring-only stub is flagged", D.screen_child(PARENT, stub) == "stub")
check("a stub parent is not flagged against itself", D.screen_child(stub, stub.replace("doc", "doc2")) == "noop_ast")

print("\nfailed:", check.failed)
sys.exit(1 if check.failed else 0)
