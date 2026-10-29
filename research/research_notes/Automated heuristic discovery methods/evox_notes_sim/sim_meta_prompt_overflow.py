"""Measure sizes of the EvoX *meta* (strategy-generation) prompt and the guide-LLM helper calls."""
import os, random, sys
os.environ.setdefault("OPENAI_API_KEY", "dummy")
from pathlib import Path
from skydiscover.optimize.config import load_config
from skydiscover.optimize.context_builder.evox import EvoxContextBuilder
from skydiscover.optimize.llm.base import LLMResponse
from skydiscover.optimize.llm import llm_pool
from skydiscover.optimize.search.base_database import Program, ProgramDatabase
from skydiscover.optimize.search.evox.database.search_strategy_db import SearchStrategy
from skydiscover.optimize.search.evox.utils.search_scorer import LogWindowScorer
from skydiscover.optimize.search.evox.utils.template import DIVERGE_TEMPLATE, REFINE_TEMPLATE
from skydiscover.optimize.config import DatabaseConfig
import skydiscover.optimize.search.evox as evox_pkg

EVOX = Path(evox_pkg.__file__).parent
SEED = (EVOX / "database" / "initial_search_strategy.py").read_text()
SEARCH_YAML = EVOX / "config" / "search.yaml"
PROB = Path("/Users/vijaybalajinarasimmabharathi/Desktop/7th-sem/spl. topics in ml/project/starter_kit/col8385_project/problems")

EX = "EXAMPLES OF DIFFERENT approaches (NOT LIMITED TO, PROPOSE YOUR OWN):\n" + "\n".join("- **Category %d**: A <-> B <-> C e.g. scipy.optimize: minimize(method='SLSQP')" % i for i in range(1, 6))
DIV = DIVERGE_TEMPLATE.replace("{GENERATED_EXAMPLES}", EX); REF = REFINE_TEMPLATE.replace("{GENERATED_EXAMPLES}", EX)

calls = []
async def fake_generate(self, system_message, messages, **kw):
    n_in = len(system_message) + sum(len(m["content"]) for m in messages)
    calls.append((system_message[:40].replace("\n", " "), n_in))
    if n_in / 3.0 > 8384:
        raise RuntimeError("simulated vLLM 400: input + 8000 max_tokens > 16384")
    return LLMResponse(text="[PROGRAM 1]\nSIGNALS OBSERVED: x\nWHAT SEEMED TO HELP: y\nPOTENTIAL KEY INSIGHT: z\n\n[PROGRAM 2]\nSIGNALS OBSERVED: x\n" if "PROGRAM" in messages[0]["content"] else "summary " * 60)
llm_pool.LLMPool.generate = fake_generate

def make_db(n, label_frac_div=0.3, label_frac_ref=0.2, seed=0, task_sys=""):
    rng = random.Random(seed)
    from skydiscover.optimize.search.evox.database.initial_search_strategy import EvolvedProgramDatabase
    db = EvolvedProgramDatabase("evox", DatabaseConfig())
    best = 0.4; ids = []
    for i in range(n):
        if rng.random() < 0.06: best += rng.random() * 0.03
        sc = max(0.0, best - rng.random() * 0.15) if rng.random() > 0.25 else 0.0   # 25% fail -> 0.0
        r = rng.random(); lab = DIV if r < label_frac_div else (REF if r < label_frac_div + label_frac_ref else "")
        par = rng.choice(ids) if ids else None
        ctx = rng.sample(ids, min(4, len(ids))) if ids else None
        p = Program(id=f"{i:08x}-aaaa-bbbb-cccc-{i:012x}", solution="x" * 10, metrics={"combined_score": sc, "n_failed": 0.0},
                    iteration_found=i, parent_id=par, other_context_ids=ctx,
                    parent_info=(lab, par) if par else None, context_info=[("", c) for c in ctx] if ctx else None)
        db.programs[p.id] = p; ids.append(p.id)
    return db

def build(task, n_iter, horizon, strat_chars, n_ctx_strats, label_frac=0.3):
    cfg = load_config(str(SEARCH_YAML))
    cfg.language = "python"
    # share_llm=true => all pools use the Qwen model; model identity irrelevant here since we stub generate()
    cb = EvoxContextBuilder(cfg)
    cb.set_templates(user_template="search_evolution_user_message")
    db_end = make_db(n_iter, label_frac_div=label_frac/2, label_frac_ref=label_frac/2)
    db_start = make_db(max(1, n_iter - horizon), label_frac_div=label_frac/2, label_frac_ref=label_frac/2)
    end_stats = db_end.get_statistics(improvement_threshold=0.01); start_stats = db_start.get_statistics(improvement_threshold=0.01)
    code = SEED + ("\n# padding\n" + "    x = 1  # filler line to emulate an evolved strategy\n" * max(0, (strat_chars - len(SEED)) // 52))
    def strat(i, score):
        return SearchStrategy(id=f"s{i}", solution=code, language="python",
                              metrics={"combined_score": score, "window_start_iteration": 0, "search_window_start_score": 0.4,
                                       "search_window_end_score": 0.45, "search_horizon": horizon},
                              metadata={"start_db_stats": start_stats, "end_db_stats": end_stats})
    parent = strat(0, 0.05)
    ctx = [strat(i + 1, 0.03) for i in range(n_ctx_strats)]
    search_stats = {"window_start_iteration": n_iter, "total_iterations": 500, "search_window_horizon": horizon,
                    "problem_description": cfg.context_builder.system_message and (PROB / task / "config.yaml").read_text() and __import__("yaml").safe_load((PROB / task / "config.yaml").read_text())["prompt"]["system_message"],
                    "evaluator_context": str(PROB / task / "evaluator.py"), "improvement_threshold": 0.01}
    calls.clear()
    prompt = cb.build_prompt(current_program={"": parent}, context={"program_metrics": parent.metrics, "other_context_programs": {"": ctx},
                             "previous_programs": [], "db_stats": end_stats, "search_stats": search_stats})
    return prompt, list(calls), end_stats

for task in ["prism", "signal_processing", "circle_packing_rect"]:
    print("=== task", task)
    for (n_iter, horizon, strat_chars, nctx, lf) in [(50, 50, 3310, 0, 0.0), (100, 50, 3310, 1, 0.3), (200, 50, 6000, 2, 0.3), (300, 50, 10000, 2, 0.3)]:
        prompt, c, stats = build(task, n_iter, horizon, strat_chars, nctx, lf)
        n = len(prompt["system"]) + len(prompt["user"])
        print(f" iter={n_iter:3d} horizon={horizon} strategy_code={strat_chars:5d}ch ctx_strategies={nctx} label_use={lf}: "
              f"FINAL META PROMPT = {n:6d} chars (~{int(n/3.5)}-{int(n/3.0)} tok) | guide calls (chars in): {[x[1] for x in c]}")
