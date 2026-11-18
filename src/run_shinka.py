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
# problems/ is next to this file (repository), or one/two levels up (submission folder, or beside it).
PROBLEMS_ROOT = next((p for p in (ROOT / "problems", ROOT.parent / "problems", ROOT.parent.parent / "problems") if p.is_dir()), ROOT / "problems")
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
    p.add_argument("--complementary", action="store_true",
                   help="idea 3: complementary crossover. Partner = program that adds most "
                        "to mean_i max(A_i, B_i); crossover rate 25%% when one exists. "
                        "Log: <output>/complementary.jsonl")
    p.add_argument("--gap-guided", action="store_true",
                   help="idea 4: choose operators from the portfolio gap and stagnation "
                        "(implies --complementary). Log: <output>/operator_mode.jsonl")
    p.add_argument("--preflight", action="store_true",
                   help="idea 1: static pre-flight gate (syntax, interface contract, "
                        "undefined names, imports, duplicates) before each evaluation; "
                        "failures go back to the model for repair. Log: "
                        "<output>/preflight_log.jsonl")
    p.add_argument("--preflight-repairs", type=int, default=None,
                   help="repair turns per patch for --preflight (default 2)")
    p.add_argument("--tie-aware", action="store_true",
                   help="experiment: divide each program's parent selection weight by the "
                        "number of programs with the same score (within ~1e-6 relative) and "
                        "deduplicate by normalized code hash")
    p.add_argument("--tie-aware-tol", type=float, default=1e-6,
                   help="relative score tolerance for tie-aware parent sampling (default 1e-6)")
    p.add_argument("--no-tie-dedupe-code", action="store_true",
                   help="disable normalized code hash deduplication when --tie-aware is on")
    p.add_argument("--behavioural-ties", action="store_true",
                   help="idea 5 (implies --tie-aware): duplicates are programs with the same "
                        "per-instance scores, and the tie penalty applies only when more than "
                        "half of the archive's top 10 have a duplicate")
    p.add_argument("--instance-aware", action="store_true",
                   help="THE method: evolve on per-instance score vectors -- behavioural "
                        "ties for parent choice, complementary partner for crossover, "
                        "crossover rate scaled by the portfolio gap -- plus the pre-flight "
                        "gate and a context budget in real tokens. One config for all tasks. "
                        "Settings go to <output>/instance_aware.json")
    p.add_argument("--ablate", default="",
                   help="with --instance-aware: comma list of parts to switch off "
                        "(gate, partner, rate, ties) or 'all' for the base arm")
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


ABLATABLE = ("gate", "partner", "rate", "ties")


def instance_aware_settings(ablate: str, problem_dir: Path):
    """Settings of the instance-aware method and its ablation arms.

    Shared by every arm (including ``--ablate all``, the base arm): the prompt
    budget counted in REAL tokens -- 16384 context, 3.8 chars/token (vLLM's own
    counts give 3.5-4.4 on these prompts), 7000 tokens kept for a diff reply (its
    p99), and whole-program replies (full / cross / fix) reserving room for the
    program instead, so a crossover partner is dropped only as a last resort.

    The three uses of the per-instance score vector, each switchable:
      ties     parent choice: duplicates = same per-instance scores (idea 5)
      partner  crossover partner maximising mean_i max(A_i, B_i) (idea 3);
               ablated = same rate decisions, usual archive partner
      rate     crossover rate = max(base, 0.5 * gap / (gap + 0.01)) (idea 4, smooth,
               no explore); ablated = fixed 0.25 whenever a partner exists
    plus the pre-flight gate (idea 1) with diff-format repairs:
      gate
    """
    off = {a.strip() for a in ablate.split(",") if a.strip()}
    if "all" in off:
        off = set(ABLATABLE)
    bad = off - set(ABLATABLE)
    if bad:
        raise SystemExit(f"--ablate: unknown part(s) {sorted(bad)}; choose from {ABLATABLE} or all")
    context, reply = 16384, 7000
    evo = dict(
        prompt_budget_enabled=True,
        prompt_budget_chars_per_token=3.8,
        prompt_budget_reply_tokens=reply,
        prompt_budget_max_input_tokens=context - reply,
        prompt_budget_rewrite_reserve=True,
    )
    if "gate" not in off:
        evo.update(preflight_enabled=True, preflight_diff_repairs=True,
                   preflight_evaluator_path=str(problem_dir / "evaluator.py"))
    use_partner, use_rate = "partner" not in off, "rate" not in off
    if use_partner or use_rate:
        # the archive of per-instance vectors is needed by either part
        evo.update(complementary_crossover_enabled=True,
                   complementary_random_partner=not use_partner)
    if use_rate:
        evo.update(gap_guided_enabled=True, gap_rate_mode="smooth",
                   gap_explore_enabled=False, gap_cross_max=0.5, gap_half=0.01)
    db = {}
    if "ties" not in off:
        db = dict(tie_aware_sampling=True, tie_aware_behavioural=True,
                  tie_aware_rel_tol=1e-6, tie_aware_dedupe_code=True)
    arm = "full" if not off else ("base" if off == set(ABLATABLE) else
                                  "no_" + "_".join(sorted(off)))
    return {"arm": arm, "ablated": sorted(off)}, evo, db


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
    if args.gap_guided:
        args.complementary = True
        evo_kwargs["gap_guided_enabled"] = True
        print("Gap-guided operator choice ON")
    if args.complementary:
        evo_kwargs["complementary_crossover_enabled"] = True
        print("Complementary crossover ON")
    if args.preflight:
        evo_kwargs["preflight_enabled"] = True
        evo_kwargs["preflight_evaluator_path"] = str(problem_dir / "evaluator.py")
        if args.preflight_repairs is not None:
            evo_kwargs["preflight_max_repairs"] = args.preflight_repairs
        print(f"Pre-flight gate ON (repairs per patch: "
              f"{evo_kwargs.get('preflight_max_repairs', 2)})")
    ia_arm = None
    db_extra: dict = {}
    if args.instance_aware:
        ia_arm, ia_evo, db_extra = instance_aware_settings(args.ablate, problem_dir)
        evo_kwargs.update(ia_evo)
        print(f"Instance-aware method ON, arm={ia_arm['arm']}: {ia_arm}")
    evo_config = EvolutionConfig(**evo_kwargs)

    db_kwargs = dict(cfg["db_config"])
    db_kwargs.update(db_extra)
    if args.behavioural_ties:
        args.tie_aware = True
        db_kwargs["tie_aware_behavioural"] = True
        print("Behavioural tie penalty ON (activation: >50% of top-10 duplicated)")
    if args.tie_aware:
        db_kwargs["tie_aware_sampling"] = True
        db_kwargs["tie_aware_rel_tol"] = float(args.tie_aware_tol)
        db_kwargs["tie_aware_dedupe_code"] = not bool(args.no_tie_dedupe_code)
        print(
            f"Tie-aware parent sampling ON: rel_tol={db_kwargs['tie_aware_rel_tol']}, "
            f"dedupe_code={db_kwargs['tie_aware_dedupe_code']}"
        )
    db_kwargs["db_path"] = str(results_dir / "programs.sqlite")  # Shinka uses this path anyway
    db_config = DatabaseConfig(**db_kwargs)

    job_config = LocalJobConfig(
        eval_program_path=str(ROOT / "shinka_eval.py"),
        extra_cmd_args={"problem": args.problem},
        time=cfg.get("eval_job_time", "00:10:00"),
        python_executable=sys.executable,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    if ia_arm is not None:
        (results_dir / "instance_aware.json").write_text(json.dumps(
            {**ia_arm, "evo": {k: evo_kwargs[k] for k in sorted(evo_kwargs)
                               if k.startswith(("prompt_budget", "preflight", "complementary", "gap_"))},
             "db": db_extra}, indent=2, default=str))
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
