#!/usr/bin/env python3
"""Run the repository's SkyDiscover pipeline.
--iterations max discovery iterations
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from skydiscover import Runner
from skydiscover.optimize.config import load_config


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
    return parser.parse_args()


async def run(
    problem: str, iterations: int | None, output: Path | None, checkpoint: Path | None
) -> int:
    problem_dir = PROBLEMS_ROOT / problem
    config = load_config(problem_dir / "config.yaml")

    # prompt.txt is the only problem-level customization.
    system_prompt = (problem_dir / "prompt.txt").read_text(encoding="utf-8")
    config.context_builder.system_message = system_prompt
    config.llm.update_model_params({"system_message": system_prompt}, overwrite=True)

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
    return asyncio.run(run(args.problem, args.iterations, args.output, args.checkpoint))


if __name__ == "__main__":
    raise SystemExit(main())
