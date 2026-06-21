#!/usr/bin/env python3
"""
Launcher script.

Usage:
    python run.py           # launch Part A GUI (default)
    python run.py --partb   # run Part B experiments + report (no GUI)
    python run.py --all     # run Part B first, then open Part A GUI
"""

import sys
import subprocess
from pathlib import Path

HERE = Path(__file__).parent


def run_partb() -> None:
    print("Running Part B experiments …")
    subprocess.run([sys.executable, str(HERE / "part_b_analysis.py")], check=True)


def run_parta() -> None:
    print("Launching Part A GUI …")
    subprocess.run([sys.executable, str(HERE / "spatial_filter_app.py")])


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--all" in args:
        run_partb()
        run_parta()
    elif "--partb" in args:
        run_partb()
    else:
        run_parta()
