"""Orchestrator: extract features → run all experiments → generate figures.

Usage:
    python benchmark/run_all.py [--device cuda] [--skip-extract] [--skip-eval] [--skip-viz]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent


def run_script(name: str, args: list[str] = ()):
    """Run a benchmark script as a subprocess."""
    script = BENCHMARK_DIR / name
    cmd = [sys.executable, str(script)] + list(args)
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(BENCHMARK_DIR))
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"\nERROR: {name} exited with code {result.returncode}")
        sys.exit(result.returncode)
    print(f"\n{name} completed in {dt:.0f}s")


def main():
    parser = argparse.ArgumentParser(description="Run full IALA benchmark pipeline")
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-extract", action="store_true",
                        help="Skip feature extraction (use cached)")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip evaluation (use cached metrics)")
    parser.add_argument("--skip-viz", action="store_true",
                        help="Skip visualization")
    parser.add_argument("--experiments", nargs="+", default=None,
                        help="Specific experiments to run (default: all)")
    args = parser.parse_args()

    device_args = ["--device", args.device] if args.device else []
    t_start = time.time()

    # Step 0: Generate splits
    print("Step 0: Generating cross-validation splits...")
    run_script("splits.py")

    # Step 1: Feature extraction
    if not args.skip_extract:
        print("\nStep 1: Feature extraction...")
        run_script("extract_features.py", ["--skip-existing"] + device_args)
    else:
        print("\nStep 1: Skipped (--skip-extract)")

    # Step 2: Evaluation
    if not args.skip_eval:
        print("\nStep 2: Running experiments...")
        eval_args = device_args[:]
        if args.experiments:
            eval_args += ["--experiments"] + args.experiments
        run_script("evaluate.py", eval_args)
    else:
        print("\nStep 2: Skipped (--skip-eval)")

    # Step 3: Visualization
    if not args.skip_viz:
        print("\nStep 3: Generating figures...")
        run_script("visualize.py")
    else:
        print("\nStep 3: Skipped (--skip-viz)")

    total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {total:.0f}s ({total/60:.1f}min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
