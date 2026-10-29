import os, io, contextlib
os.environ.setdefault("OPENAI_API_KEY","dummy")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    import runpy
    ns = runpy.run_path("sim_meta_prompt.py")
from skydiscover.optimize.llm import llm_pool
from skydiscover.optimize.llm.base import LLMResponse
store = []
async def gen(self, system_message, messages, **kw):
    store.append((system_message, messages[0]["content"]))
    return LLMResponse(text="x")
llm_pool.LLMPool.generate = gen
build = ns["build"]
prompt, c, stats = build("prism", 100, 50, 3310, 1, 0.0)
sysm, user = store[-1]
print("batch sys chars", len(sysm), "user chars", len(user))
i = user.find("STATS (includes"); j = user.find("Population Statistics Change")
print("split sizes: task_description+code before STATS:", i, " stats text:", len(user)-i)
print(user[i:i+3500])
print("....")
print(user[-1500:])
