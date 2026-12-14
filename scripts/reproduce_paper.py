#!/usr/bin/env python3
"""End-to-end reproduction driver for the SWGLR paper (supports --smoke-test or full run)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    print(f"[reproduce] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reproduce experiments, tables, and figures.")
    p.add_argument("--smoke-test", action="store_true", help="Fast validation run on reduced grid.")
    p.add_argument("--include-fashion-mnist", action="store_true", help="Also run Fashion-MNIST stage.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    p.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    py = sys.executable
    smoke_flag = ["--smoke-test"] if args.smoke_test else []

    # 1. Unit tests
    _run([py, "-m", "pytest", "-v"])

    # 2. Core Two Moons stages
    for stage in ("pilot", "diagnostics", "main", "ablations", "snapshots"):
        _run(
            [
                py,
                "scripts/run_experiments.py",
                "--stage",
                stage,
                "--raw-dir",
                str(args.raw_dir),
                "--workers",
                str(args.workers),
                *smoke_flag,
            ]
        )

    # 3. Optional Fashion-MNIST real-world validation
    if args.include_fashion_mnist:
        _run(
            [
                py,
                "scripts/run_experiments.py",
                "--stage",
                "fashion_mnist",
                "--raw-dir",
                str(args.raw_dir),
                "--workers",
                str(args.workers),
                *smoke_flag,
            ]
        )

    # 4. Tables & figures
    _run(
        [
            py,
            "scripts/generate_tables.py",
            "--raw-dir",
            str(args.raw_dir),
            "--tables-dir",
            str(args.tables_dir),
        ]
    )
    _run(
        [
            py,
            "scripts/generate_figures.py",
            "--raw-dir",
            str(args.raw_dir),
            "--figures-dir",
            str(args.figures_dir),
        ]
    )
    print("[reproduce] Complete.")


if __name__ == "__main__":
    main()
