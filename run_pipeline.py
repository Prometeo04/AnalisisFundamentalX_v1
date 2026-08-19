"""
Orchestrator for the S&P 500 IT screener pipeline.

Runs all 6 steps in order:
    1. universe_v1.py   — download S&P 500 IT tickers
    2. fetch_v1.py      — fetch ratios via finratios
    3. normalize_v1.py  — winsorize + z-score per bucket
    4. dimensions_v1.py — compute 7 dimension scores per ticker
    5. rankings_v1.py   — apply weights + tilts, produce 12 rankings
    6. report_v3.py     — generate 12 PNGs + Telegram message (Spanish)
    7. send_v1.py       — deliver to Telegram

Bi-weekly gating
----------------
The GitHub Actions workflow triggers every Monday. This script decides
whether the run should actually execute or exit silently, based on the
ISO week number:
    - Even weeks: run.
    - Odd weeks:  skip.
This gives approximately one run every two weeks without needing a
complex date-based cron.

Local testing
-------------
Pass --force to run regardless of week parity (useful for manual test
or dispatch from the GitHub UI):
    python run_pipeline.py --force
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

PIPELINE_STEPS = [
    "universe_v1.py",
    "fetch_v1.py",
    "normalize_v1.py",
    "dimensions_v1.py",
    "rankings_v1.py",
    "report_v3.py",
    "send_v1.py",
]


def should_run_this_week(force: bool) -> bool:
    """
    True if the pipeline should run today. When --force is passed, always
    returns True. Otherwise, returns True on even ISO week numbers only.
    """
    if force:
        return True
    week = date.today().isocalendar().week
    return week % 2 == 0


def run_step(script: str) -> None:
    """Run a pipeline step as a subprocess, streaming its output."""
    print(f"\n{'=' * 60}")
    print(f"Running: {script}")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, script],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Step {script} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force run regardless of bi-weekly gating.",
    )
    args = parser.parse_args()

    today = date.today()
    week = today.isocalendar().week
    print(f"Pipeline run — {today.isoformat()} (ISO week {week})")

    if not should_run_this_week(args.force):
        print(f"Odd week ({week}), skipping this run. Next run in 7 days.")
        return

    print(f"Even week ({week}) — running full pipeline.")

    # Validate that all step scripts exist before starting
    missing = [s for s in PIPELINE_STEPS if not Path(s).exists()]
    if missing:
        raise FileNotFoundError(f"Missing pipeline scripts: {missing}")

    for step in PIPELINE_STEPS:
        run_step(step)

    print(f"\n{'=' * 60}")
    print("Pipeline completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
