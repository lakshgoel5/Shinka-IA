"""Run one (task, search method, seed) experiment under the fixed protocol and log a manifest.

  python run_task.py --task prism --seed 0 --search evox --out-root runs
  python run_task.py --task prism --seed 0 --iterations 20 --wallclock-h 0.1   # smoke test

What it does (so every run is comparable and reproducible):
  * loads problems/<task>/config.yaml (fixed LLM + budget; prompt.txt text is already inside it)
  * applies only: search type, DB random seed, iteration cap, optional api_base / output dir
  * enforces the per-task wall-clock limit (5 h; 10 h for the two math tasks) by SIGTERM
  * writes <out>/config.resolved.yaml and <out>/manifest.json (versions, timings, exit status)

It never changes the generator model, precision or decoding parameters.
"""
import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _first_existing(*cands):
    """First candidate path that exists (works for the team-repo layout and the original local layout)."""
    for c in cands:
        if c.exists():
            return c
    return cands[0]


PROBLEMS = _first_existing(ROOT / "problems", ROOT / "starter_kit" / "col8385_project" / "problems")
SKYDISCOVER_DIR = _first_existing(ROOT / "skydiscover", ROOT / "papers" / "P8_SkyDiscover", ROOT / "vendor" / "skydiscover")
WALLCLOCK_H = {"prism": 5, "cloudcast": 5, "signal_processing": 5,
               "heilbronn_triangle": 10, "circle_packing_rect": 10}


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(WALLCLOCK_H))
    ap.add_argument("--search", default="evox")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iterations", type=int, default=500, help="evaluation budget (protocol: <= 500)")
    ap.add_argument("--wallclock-h", type=float, default=None, help="override only for smoke tests")
    ap.add_argument("--out-root", default=str(ROOT / "runs"))
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--tag", default="", help="label for the method variant / ablation, part of the out dir")
    ap.add_argument("--env", action="append", default=[], metavar="AHD_X=val",
                    help="harness switches (see ahd_patches.py), e.g. AHD_DIFF_MODE=tolerant; logged in the manifest")
    ap.add_argument("--set", action="append", default=[], metavar="a.b.c=value",
                    help="extra config override (YAML-parsed value); log them in the report")
    a = ap.parse_args()
    if a.iterations > 500:
        sys.exit("protocol: at most 500 evaluations per task")

    pdir = PROBLEMS / a.task
    cfg = yaml.safe_load((pdir / "config.yaml").read_text())
    cfg.setdefault("search", {})["type"] = a.search
    cfg["search"].setdefault("database", {})["random_seed"] = a.seed
    cfg["max_iterations"] = a.iterations
    if a.api_base:
        cfg.setdefault("llm", {})["api_base"] = a.api_base
    for kv in a.set:
        k, v = kv.split("=", 1)
        d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(v)

    name = f"{a.search}{('-' + a.tag) if a.tag else ''}"
    out = Path(a.out_root) / a.task / name / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.resolved.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    limit_s = (a.wallclock_h if a.wallclock_h is not None else WALLCLOCK_H[a.task]) * 3600
    cmd = [sys.executable, str(HERE / "run_ahd.py"), "optimize",
           str(pdir / "initial_program.py"), str(pdir / "evaluator.py"),
           "--config", str(cfg_path), "--output", str(out / "output"),
           "--iterations", str(a.iterations), "--log-level", "INFO"]
    manifest = {"task": a.task, "search": a.search, "tag": a.tag, "seed": a.seed,
                "iterations_cap": a.iterations, "wallclock_limit_s": limit_s,
                "overrides": a.set, "env": a.env, "cmd": cmd, "host": platform.node(),
                "python": sys.version.split()[0], "skydiscover_rev": git_rev(SKYDISCOVER_DIR),
                "start": time.time(), "status": "running"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    env = dict(os.environ, AHD_LOG_DIR=str(out / "ahd_logs"))
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    t0 = time.monotonic()
    with open(out / "run.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            rc = proc.wait(timeout=limit_s)
            status = "completed" if rc == 0 else f"failed(rc={rc})"
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)  # checkpoints are written every 10 iterations
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            status = "wallclock_limit"
    manifest.update(status=status, wall_s=time.monotonic() - t0, end=time.time())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[{a.task}/{name}/seed{a.seed}] {status} in {manifest['wall_s']:.1f}s -> {out}")


if __name__ == "__main__":
    main()
