#!/usr/bin/env python3
"""Run the repository's SkyDiscover pipeline.
--iterations max discovery iterations
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from skydiscover import Runner
from skydiscover.optimize.config import apply_overrides, load_config


ROOT = Path(__file__).resolve().parent
PROBLEMS_ROOT = ROOT / "problems"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SkyDiscover on one of the repository benchmark problems."
    )
    parser.add_argument(
        "problem",
        choices=sorted(
            path.name
            for path in PROBLEMS_ROOT.iterdir()
            if path.is_dir() and not path.name.startswith("__")
        ),
        help="Problem directory under problems/",
    )
    parser.add_argument(
        "--iterations",
        "-i",
        type=int,
        default=None,
        help="Maximum number of discovery iterations (defaults to config.yaml)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Directory for SkyDiscover output",
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help=(
            "Override config.yaml's llm.api_base (e.g. "
            "http://<gpu-node-hostname>:8000/v1 to point a CPU-only job at a "
            "vLLM server running on a different node). Config files are left "
            "untouched; the override is applied in-process to config.llm and "
            "config.llm.guide_models/evaluator_models before the run starts."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Resume from this checkpoint directory (e.g. "
            "<output>/checkpoints/checkpoint_250). Reloads the scored solution "
            "population and continues the iteration counter; the EvoX "
            "search-strategy state (any LLM-evolved sampling strategy, "
            "stagnation counter) is NOT restored and restarts from the stock "
            "strategy. --iterations counts iterations from the resume point, "
            "not an absolute target: to reach iteration 500 after resuming "
            "from checkpoint_250, pass --iterations 250."
        ),
    )
    parser.add_argument(
        "--arm",
        choices=sorted(ARMS),
        default="stock",
        help=(
            "Search-procedure arm (see ARMS in this file). 'stock' = unmodified EvoX, nothing from ahd/ is "
            "installed. Other arms switch on the opt-in harness features in ahd/ahd_patches.py."
        ),
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="AHD_X=val",
        help="Extra harness switch on top of the arm (repeatable), e.g. --env AHD_STAG_REL=0.001",
    )
    parser.add_argument(
        "--switch-interval",
        type=int,
        default=None,
        help="Override search.switch_interval (EvoX stagnation iterations before strategy evolution); "
        "use a huge number to switch strategy evolution off.",
    )
    parser.add_argument(
        "--max-evals",
        type=int,
        default=0,
        help="Stop after this many real candidate evaluations (0 = off); counts evaluations, not attempts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed of the program database (parent and context selection). LLM sampling is not seeded.",
    )
    return parser.parse_args()


# Harness features per arm. Everything is off for 'stock'. The same code and the same flags run on every task.
_BASE = {"AHD_SCREEN": "1", "AHD_TOKEN_BUDGET": "8250"}
ARMS = {
    "stock": {},
    "safe": dict(_BASE),                                            # screens + token budget + logging
    "valid": {**_BASE, "AHD_VALID_ONLY": "1", "AHD_BOOTSTRAP": "1"},  # + valid-only parents, bootstrap note
    "valid_nometa": {**_BASE, "AHD_VALID_ONLY": "1", "AHD_BOOTSTRAP": "1", "_SWITCH": "100000"},  # strategy evolution off
    "valid_stag": {**_BASE, "AHD_VALID_ONLY": "1", "AHD_BOOTSTRAP": "1", "AHD_STAG_REL": "0.001"},
}
# Soundness ideas (notes/SOUNDNESS_PLAN.md): each adds one component to `valid`.
_VALID = ARMS["valid"]
ARMS.update({
    "v_gate": {**_VALID, "AHD_GATE": "1"},                                  # idea 5
    "v_idea": {**_VALID, "AHD_IDEA": "1"},                                  # idea 6, plan before code, not reviewed
    "v_ideagate": {**_VALID, "AHD_IDEA": "1", "AHD_IDEA_GATE": "1"},        # idea 6, plan reviewed by the strict critic
    "v_fb": {**_VALID, "AHD_FEEDBACK": "1"},                                # idea 7, three-lens critic
    "v_fbplain": {**_VALID, "AHD_FEEDBACK": "1", "AHD_CRITIC_FORM": "plain"},  # idea 7, plain critic (A1)
    "v_pivot": {**_VALID, "AHD_PIVOT": "1", "AHD_STAG_REL": "0.001"},       # idea 8
    "v_rel": {**_VALID, "AHD_RELATIVE": "1"},                               # idea 11
    "v_hint": {**_VALID, "AHD_HINT": "1"},                                  # control: problems/<task>/hint.txt added to the prompt
})


def install_ahd(arm: str, extra_env: list, output: Path | None, max_evals: int) -> dict:
    """Set the AHD_* switches for this arm and install the patches. Returns the resolved switches."""
    import os
    import sys

    sw = {k: v for k, v in ARMS[arm].items() if not k.startswith("_")}
    for kv in extra_env:
        k, _, v = kv.partition("=")
        sw[k] = v
    if max_evals:
        sw["AHD_MAX_EVALS"] = str(max_evals)
    if arm == "stock" and not sw:
        return {}
    out = output if output is not None else ROOT / "outputs" / "adhoc"
    sw.setdefault("AHD_LOG_DIR", str(out / "ahd_logs"))
    os.environ.update(sw)
    sys.path.insert(0, str(ROOT / "ahd"))
    import ahd_patches

    ahd_patches.install()
    return sw


async def run(
    problem: str,
    iterations: int | None,
    output: Path | None,
    checkpoint: Path | None,
    api_base: str | None,
    arm: str = "stock",
    extra_env: list | None = None,
    switch_interval: int | None = None,
    max_evals: int = 0,
    seed: int | None = None,
) -> int:
    problem_dir = PROBLEMS_ROOT / problem
    config = load_config(problem_dir / "config.yaml")
    sw = install_ahd(arm, extra_env or [], output, max_evals)
    if sw:
        print(f"AHD arm '{arm}' active: {sw}")
    if switch_interval is None and "_SWITCH" in ARMS[arm]:
        switch_interval = int(ARMS[arm]["_SWITCH"])
    if switch_interval is not None:
        config.search.switch_interval = switch_interval
        print(f"search.switch_interval -> {switch_interval}")

    if seed is not None:
        config.search.database.random_seed = seed
        print(f"search.database.random_seed -> {seed}")

    # prompt.txt is the only problem-level customization.
    system_prompt = (problem_dir / "prompt.txt").read_text(encoding="utf-8")
    hint_file = problem_dir / "hint.txt"
    if os.environ.get("AHD_HINT") == "1" and hint_file.exists():  # text-only hint, placed before the search advice
        hint, cut = hint_file.read_text(encoding="utf-8").strip(), system_prompt.find("WHEN PROGRESS STALLS")
        cut = cut if cut >= 0 else len(system_prompt)
        system_prompt = f"{system_prompt[:cut]}{hint}\n\n{system_prompt[cut:]}"
        print(f"hint added from {hint_file}")
    config.context_builder.system_message = system_prompt
    config.llm.update_model_params({"system_message": system_prompt}, overwrite=True)

    if api_base:
        # Same override for every task; config.yaml files are untouched —
        # this only changes which host:port the LLM calls go to (e.g. a
        # shared vLLM server on a GPU node reached from a CPU-only node).
        apply_overrides(config, api_base=api_base)
        print(f"Overriding llm.api_base -> {api_base}")

    runner = Runner(
        evaluation_file=str(problem_dir / "evaluator.py"),
        initial_program_path=str(problem_dir / "initial_program.py"),
        config=config,
        output_dir=str(output) if output is not None else None,
    )
    if checkpoint is not None:
        if not checkpoint.exists():
            print(f"Checkpoint directory not found: {checkpoint}")
            return 1
        print(f"Resuming from checkpoint: {checkpoint}")
    best = await runner.run(
        iterations=iterations,
        checkpoint_path=str(checkpoint) if checkpoint is not None else None,
    )

    if best is None:
        print("Discovery complete: no valid program was produced.")
        return 1

    print("Discovery complete.")
    print(f"Best score: {best.metrics.get('combined_score', 'unavailable')}")
    print(f"Output: {runner.output_dir}")
    return 0


def main() -> int:
    args = parse_args()
    return asyncio.run(
        run(
            args.problem, args.iterations, args.output, args.checkpoint, args.api_base,
            args.arm, args.env, args.switch_interval, args.max_evals, args.seed,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
