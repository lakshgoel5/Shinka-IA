"""Fake OpenAI-compatible chat server for plumbing tests (NOT a real experiment).

Stands in for the vLLM Qwen server so the SkyDiscover/EvoX loop can be exercised
on a laptop. It emulates a weak generator: some replies are valid SEARCH/REPLACE
diffs, others are prose, syntax errors or crashing code. Every request is logged
to MOCK_LOG (jsonl) with the prompt size, which is the main thing we want to
measure locally (16k-token context budget).

  python mock_llm.py --port 8000 --log mock_requests.jsonl [--seed 0]
"""
import argparse
import json
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_EVOX_SEED = "skydiscover/optimize/search/evox/database/initial_search_strategy.py"


def _find_seed_strategy():
    """Locate EvoX's seed strategy file: installed package first, then common checkout locations."""
    try:
        import importlib.util
        spec = importlib.util.find_spec("skydiscover")
        if spec and spec.submodule_search_locations:
            p = Path(list(spec.submodule_search_locations)[0]).parent / _EVOX_SEED
            if p.exists():
                return p
    except Exception:  # noqa: BLE001
        pass
    root = Path(__file__).resolve().parent.parent
    for base in (root / "skydiscover", root / "papers" / "P8_SkyDiscover", root / "vendor" / "skydiscover"):
        if (base / _EVOX_SEED).exists():
            return base / _EVOX_SEED
    raise SystemExit("cannot find skydiscover (pip install -e <skydiscover checkout> first)")


SEED_STRATEGY = _find_seed_strategy()

# Valid edits against the *initial* prism program (only match until the parent changes,
# which also emulates "diff does not apply" failures).
# NOTE: SkyDiscover's apply_diff needs exact whole-line matches, indentation included.
I4, I16 = " " * 4, " " * 16
PRISM_DIFFS = [
    (I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)",
     I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo) * m.model_size, reverse=True)"),
    (I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo), reverse=True)",
     I4 + "sorted_models = sorted(models, key=lambda m: (m.req_rate / m.slo) / max(1, 80 - m.model_size), reverse=True)"),
    (I16 + "current_ratio = weighted_req_rate[gpu_id] / shared_kv[gpu_id]",
     I16 + "current_ratio = (weighted_req_rate[gpu_id] + model.req_rate / model.slo) / (shared_kv[gpu_id] - model.model_size + 1e-9)"),
]


def make_diff(search, replace):
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


class Handler(BaseHTTPRequestHandler):
    rng = random.Random(0)
    log_path = "mock_requests.jsonl"
    mode = "canned"          # "anchor": always return a valid unique edit after '# EVOLVE-BLOCK-START' (grows the population)
    dump_path = None
    counter = 0

    def log_message(self, *a):  # silence
        pass

    def _reply(self, content, extra=None):
        body = json.dumps({
            "id": "mock", "object": "chat.completion", "created": int(time.time()),
            "model": "mock", "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": len(content) // 4, "total_tokens": 0},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = b'{"object":"list","data":[{"id":"mock","object":"model"}]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        msgs = req.get("messages", [])
        text = "\n".join(m.get("content", "") if isinstance(m.get("content"), str) else str(m.get("content"))
                         for m in msgs)
        is_strategy = "EvolvedProgramDatabase" in text and "def sample" in text
        is_ping = req.get("max_tokens") == 1
        kind = "ping" if is_ping else ("strategy" if is_strategy else "solution")
        r = self.rng.random()
        if self.dump_path and not is_ping:
            with open(self.dump_path, "a") as f:
                f.write(json.dumps({"kind": "strategy" if is_strategy else "solution", "messages": msgs}) + "\n")
        if is_ping:
            out = "ok"
        elif "You review one heuristic program" in text:   # critic (ahd/critic.py)
            out = json.dumps({"verdict": "BREAKS" if r < 0.5 else "HOLDS", "severity": 5 if r < 0.3 else 2,
                              "premise": "p", "risk": "r", "repair": "fix"}) if r < 0.9 else "not json"
            kind = "critic"
        elif "You review a search for heuristic programs" in text:
            out = json.dumps({"premise": "assumption", "risk": "limits", "repair": "other direction"})
            kind = "pivot"
        elif "You design algorithms" in text:
            out = "Use a different ordering of the models."
            kind = "idea"
        elif is_strategy:
            code = SEED_STRATEGY.read_text()
            if r < 0.3:                      # emulate a broken strategy
                code = code.replace("def sample", "def sampel")
            out = f"```python\n{code}\n```"
        elif "label" in text.lower() and "variation" in text.lower() and "diff" not in text.lower():
            out = "Explore structurally different placements.\n\nRefine the current heuristic locally."
        elif self.mode == "anchor":
            Handler.counter += 1
            out = make_diff("# EVOLVE-BLOCK-START", f"# EVOLVE-BLOCK-START\n# variant {Handler.counter}")
            kind = "solution/anchor"
        else:
            if r < 0.45:
                s, rep = self.rng.choice(PRISM_DIFFS)
                out = "Improving the ordering.\n" + make_diff(s, rep)
                kind = "solution/valid-diff"
            elif r < 0.65:
                out = "I would use a bin packing approach with a binary search over the KVPR threshold."
                kind = "solution/prose"
            elif r < 0.80:
                out = make_diff("this text is not in the program", "x = (")
                kind = "solution/nonmatching-diff"
            else:
                out = ("```python\ndef compute_model_placement(gpu_num, models):\n    raise RuntimeError('boom')\n```")
                kind = "solution/full-rewrite-crash"
        with open(self.log_path, "a") as f:
            f.write(json.dumps({"t": time.time(), "kind": kind, "prompt_chars": len(text),
                                "max_tokens": req.get("max_tokens"), "reply_chars": len(out)}) + "\n")
        self._reply(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log", default="mock_requests.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="canned", choices=["canned", "anchor"])
    ap.add_argument("--dump-prompts", default=None)
    a = ap.parse_args()
    Handler.mode = a.mode
    Handler.dump_path = a.dump_prompts
    Handler.rng = random.Random(a.seed)
    Handler.log_path = a.log
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
