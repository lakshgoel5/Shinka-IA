import os, io, contextlib
os.environ.setdefault("OPENAI_API_KEY","dummy")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import runpy
    ns = runpy.run_path("sim_meta_prompt_real.py")
build = ns["build"]
print("batch-summary guide call input chars (1 context strategy, 50-iter window), by label usage fraction")
for lf in [0.0, 0.1, 0.3, 0.6]:
    prompt, c, stats = build("prism", 150, 50, 3310, 1, lf)
    print(f"  label_use={lf:.1f}: guide-call input chars = {[x[1] for x in c][-1]}  (~{int([x[1] for x in c][-1]/3.5)}-{int([x[1] for x in c][-1]/3.0)} tok)  vs 16384-8000=8384 tok input budget")
print("2 context strategies:")
for lf in [0.0, 0.3]:
    prompt, c, stats = build("prism", 250, 50, 6000, 2, lf)
    print(f"  label_use={lf:.1f}: {[x[1] for x in c][-1]} chars")
