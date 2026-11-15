#!/usr/bin/env python3
"""Run ShinkaEvolve on one of the repository benchmark problems.

Counterpart of run_skydiscover.py: same prompt (shinka_problems/<task>/prompt.txt), seed
program, evaluator, fixed generator and 500-evaluation budget; settings shared by all
tasks live in shinka_config.yaml.

--iterations is the TOTAL number of evaluated proposals (excluding the seed), not
"additional" ones: to resume a stopped run, re-run the exact same command (Shinka
continues from the sqlite DB in --output). Failed / invalid proposals count too.

best/best_program.py is (re)written from the DB on exit so the val-scoring command
is identical to the EvoX one. `--export-best-only` does just that for a killed run.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PROBLEMS_ROOT = ROOT / "problems"
DEFAULT_CONFIG = ROOT / "shinka_config.yaml"

# Cluster nodes have no internet: never try to refresh the models.dev price catalog.
os.environ.setdefault("SHINKA_PRICING_MODE", "offline")
os.environ.setdefault("LOCAL_OPENAI_API_KEY", "local")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "problem",
        choices=sorted(
            d.name for d in PROBLEMS_ROOT.iterdir() if d.is_dir() and not d.name.startswith("__")
        ),
    )
    p.add_argument("--iterations", "-i", type=int, default=500,
                   help="total evaluated proposals excluding the seed (default 500)")
    p.add_argument("--output", "-o", default=None,
                   help="results dir (default outputs/shinka/<problem>_baseline)")
    p.add_argument("--api-base", default=None, help="override llm.api_base from the config")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--prompt-budget", action="store_true",
                   help="experiment: keep the input prompt under a token budget by dropping "
                        "the least valuable sections first (old inspirations -> compact "
                        "inspirations -> feedback only -> bare minimum -> truncated program). "
                        "Off by default; decisions go to <output>/prompt_budget.jsonl")
    p.add_argument("--prompt-budget-input-tokens", type=int, default=None,
                   help="input-token budget for --prompt-budget (default 13384 = 16384 "
                        "context - 3000 for the reply). Lower it to test whether SHORTER "
                        "prompts raise the valid rate")
    p.add_argument("--forcing-rewrite", action="store_true",
                   help="experiment: tag every program with '# FAMILY: ...' and add the "
                        "'family_rewrite' operator (~15%% of calls) that forces rewriting "
                        "with a different algorithmic family from the incumbent")
    p.add_argument("--forcing-rewrite-prob", type=float, default=0.15,
                   help="probability of the family_rewrite operator when --forcing-rewrite "
                        "is enabled (default 0.15)")
    p.add_argument("--incubation", action="store_true",
                   help="idea 2: protected incubation of new algorithm families "
                        "(implies --forcing-rewrite). Log: <output>/incubation.jsonl")
    p.add_argument("--incubation-members", type=int, default=None,
                   help="m: evaluated members per incubating family (default 4)")
    p.add_argument("--export-best-only", action="store_true",
                   help="only write best/ from an existing DB, do not run")
    return p.parse_args()


def export_best(results_dir: Path) -> None:
    db = results_dir / "programs.sqlite"
    if not db.exists():
        print(f"[export] no DB at {db}")
        return
    con = sqlite3.connect(str(db))
    row = con.execute(
        "SELECT id, code, combined_score, generation FROM programs "
        "WHERE correct = 1 ORDER BY combined_score DESC, generation ASC LIMIT 1"
    ).fetchone()
    n_total, n_ok = con.execute(
        "SELECT COUNT(*), COALESCE(SUM(correct), 0) FROM programs"
    ).fetchone()
    con.close()
    if row is None:
        print("[export] no correct program in DB")
        return
    pid, code, score, gen = row
    best = results_dir / "best"
    best.mkdir(parents=True, exist_ok=True)
    (best / "best_program.py").write_text(code)
    (best / "best_program_info.json").write_text(json.dumps(
        {"id": pid, "generation": gen, "combined_score": score,
         "n_programs": n_total, "n_correct": n_ok}, indent=2))
    print(f"Best score: {score}  (generation {gen}, {n_ok}/{n_total} programs correct)")
    print(f"Best program: {best / 'best_program.py'}")


def install_top_p(top_p: float) -> None:
    """Shinka's kwargs sampler has no top_p; inject it for every LLM call."""
    import shinka.llm.kwargs as kw
    import shinka.llm.llm as llm_mod

    orig = kw.sample_model_kwargs

    def patched(*a, **k):
        d = orig(*a, **k)
        d["top_p"] = top_p
        return d

    kw.sample_model_kwargs = patched
    llm_mod.sample_model_kwargs = patched


def main() -> None:
    args = parse_args()
    results_dir = Path(args.output or ROOT / "outputs" / "shinka" / f"{args.problem}_baseline").resolve()
    if args.export_best_only:
        export_best(results_dir)
        return

    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    cfg = yaml.safe_load(Path(args.config).read_text())
    llm = cfg["llm"]
    api_base = args.api_base or llm["api_base"]
    problem_dir = PROBLEMS_ROOT / args.problem

    install_top_p(float(llm["top_p"]))

    evo_kwargs = dict(cfg["evo_config"])
    evo_kwargs.update(
        task_sys_msg=(problem_dir / "prompt.txt").read_text(),
        init_program_path=str(problem_dir / "initial_program.py"),
        results_dir=str(results_dir),
        num_generations=args.iterations + 1,  # generation 0 is the seed
        llm_models=[f"local/{llm['model']}@{api_base}"],
        llm_kwargs={"temperatures": [float(llm["temperature"])],
                    "max_tokens": int(llm["max_tokens"])},
    )
    if args.prompt_budget:
        # Same switch for every task; shinka_config.yaml stays untouched.
        evo_kwargs["prompt_budget_enabled"] = True
        if args.prompt_budget_input_tokens:
            evo_kwargs["prompt_budget_max_input_tokens"] = args.prompt_budget_input_tokens
        print("Prompt budget ON: input <= "
              f"{evo_kwargs.get('prompt_budget_max_input_tokens', 13384)} tokens")
    if args.incubation:
        args.forcing_rewrite = True
        evo_kwargs["incubation_enabled"] = True
        if args.incubation_members is not None:
            evo_kwargs["incubation_members"] = args.incubation_members
        print(f"Incubation ON (m={evo_kwargs.get('incubation_members', 4)})")
    if args.forcing_rewrite:
        fw_prob = float(args.forcing_rewrite_prob)
        base_types = list(evo_kwargs.get("patch_types", ["diff", "full", "cross"]))
        base_probs = list(evo_kwargs.get("patch_type_probs", [0.6, 0.3, 0.1]))
        if "family_rewrite" not in base_types:
            scale = max(0.0, 1.0 - fw_prob)
            scaled_probs = [round(p * scale, 6) for p in base_probs]
            # Adjust first prob so sum is exact 1.0
            scaled_probs[0] = round(1.0 - sum(scaled_probs[1:]) - fw_prob, 6)
            evo_kwargs["patch_types"] = base_types + ["family_rewrite"]
            evo_kwargs["patch_type_probs"] = scaled_probs + [round(fw_prob, 6)]
        evo_kwargs["forcing_rewrite_enabled"] = True
        evo_kwargs["forcing_rewrite_prob"] = fw_prob
        print(
            f"Forcing rewrite ON: patch_types={evo_kwargs['patch_types']} "
            f"probs={evo_kwargs['patch_type_probs']}"
        )
    evo_config = EvolutionConfig(**evo_kwargs)

    db_kwargs = dict(cfg["db_config"])
    db_kwargs["db_path"] = str(results_dir / "programs.sqlite")  # Shinka uses this path anyway
    db_config = DatabaseConfig(**db_kwargs)

    job_config = LocalJobConfig(
        eval_program_path=str(ROOT / "shinka_eval.py"),
        extra_cmd_args={"problem": args.problem},
        time=cfg.get("eval_job_time", "00:10:00"),
        python_executable=sys.executable,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    runner = ShinkaEvolveRunner(
        evo_config=evo_config,
        job_config=job_config,
        db_config=db_config,
        max_evaluation_jobs=cfg["max_evaluation_jobs"],
        max_proposal_jobs=cfg["max_proposal_jobs"],
        max_db_workers=cfg["max_db_workers"],
        verbose=True,
    )
    try:
        runner.run()
    finally:
        export_best(results_dir)


if __name__ == "__main__":
    main()
