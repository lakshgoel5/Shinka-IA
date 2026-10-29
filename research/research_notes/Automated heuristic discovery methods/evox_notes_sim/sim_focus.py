import os, io, contextlib
os.environ.setdefault("OPENAI_API_KEY","dummy")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import runpy
    ns = runpy.run_path("sim_meta_prompt_real.py")
import skydiscover.optimize.context_builder.evox.builder as B
build = ns["build"]
# monkeypatch to pass previous_programs from db_stats the way the controller does (_build_prompt)
orig = B.EvoxContextBuilder.build_prompt
def patched(self, current_program, context=None, **kw):
    context = dict(context or {})
    context["previous_programs"] = context["db_stats"].get("previous_programs", [])
    return orig(self, current_program, context, **kw)
B.EvoxContextBuilder.build_prompt = patched
prompt, c, stats = build("prism", 150, 50, 3310, 1, 0.1)
u = prompt["user"]
i = u.find("## Current Search Program")
print(u[i:i+900])
j = u.find("## Your Algorithm's Search Window")
print("-----"); print(u[j:j+900])
