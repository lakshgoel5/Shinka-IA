"""Real-token statistics of logged prompts (from mock_llm.py --dump-prompts) using the Qwen tokenizer.

Qwen3-Coder shares the Qwen2.5 vocabulary, so the Qwen2.5-1.5B-Instruct tokenizer from the local
HF cache is used (no download). Chat-template overhead is approximated at 8 tokens per message + 3.

  python prompt_stats.py dump_prism.jsonl [dump_cloudcast.jsonl ...]
"""
import glob
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

CTX, MAX_OUT = 16384, 8000
BUDGET = CTX - MAX_OUT


def load_tok():
    p = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/tokenizer.json"))
    if not p:
        raise SystemExit("Qwen tokenizer not found in HF cache")
    return Tokenizer.from_file(p[0])


def n_tokens(tok, messages):
    t = 3
    for m in messages:
        c = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
        t += 8 + len(tok.encode(c).ids)
    return t


def main():
    tok = load_tok()
    print(f"input budget with max_tokens={MAX_OUT}: {BUDGET} tokens\n")
    print(f"{'task':<22}{'kind':<10}{'n':>3}  {'chars min/max':>15}  {'tokens min/max':>15}  {'chars/tok':>9}  over-budget")
    for f in sys.argv[1:]:
        task = Path(f).stem.replace("dump_", "")
        rows = [json.loads(l) for l in open(f)]
        for kind in ("solution", "strategy"):
            rs = [r for r in rows if r["kind"] == kind]
            if not rs:
                continue
            toks = [n_tokens(tok, r["messages"]) for r in rs]
            chars = [sum(len(m["content"]) if isinstance(m["content"], str) else 0 for m in r["messages"]) for r in rs]
            over = sum(t > BUDGET for t in toks)
            print(f"{task:<22}{kind:<10}{len(rs):>3}  {min(chars):>6}/{max(chars):<8}  {min(toks):>6}/{max(toks):<8}  "
                  f"{sum(chars)/sum(toks):>9.2f}  {over}/{len(rs)}")
        sol = [r for r in rows if r["kind"] == "solution"]
        if sol:
            seq = [n_tokens(tok, r["messages"]) for r in sol]
            print(f"{'':<22}tokens by iteration (contexts grow 0->4): {seq}")


if __name__ == "__main__":
    main()
