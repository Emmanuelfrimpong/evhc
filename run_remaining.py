#!/usr/bin/env python3
"""Run the experiments still outstanding for paper P1, then rebuild every figure.

Made to be run straight from PyCharm: right-click this file and choose Run. It works out its
own location, so you do not need to set a working directory, a PYTHONPATH, or anything else.

What it does, in order:

  1. E4, the attack grid, on the headline feeder (kerber_village). This is the last real gap in
     the paper. About 45 minutes.
  2. The synchrony analysis on that grid, which produces Figure 7 and the numbers behind the
     discussion section.
  3. Every results figure, regenerated from the saved run files into 02_Documents/figures.
  4. Optionally S4, the convex-program strategy, which is slow (several hours) and is therefore
     off by default. Turn it on with RUN_S4 = True below.

Each step is skipped if its output already exists, so the script is safe to re-run after an
interruption. Delete the matching folder under runs/ to force a step to run again.

If the machine runs short of memory, lower JOBS to 2. Four worker processes on the 57-home
feeder need roughly 4 GB.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

# ----------------------------------------------------------------- settings you may change
JOBS = 4            # parallel worker processes. Drop to 2 on a machine with under 8 GB of RAM.
DAYS = 500          # Monte Carlo days per configuration. The paper uses 500.
SEEDS = 10          # random seeds. The paper uses 10.
FEEDER = "kerber_village"
CHARGER = 7.4       # kW. The headline charger power.
WEAK = ["W3", "W4", "W5", "W6"]      # the weakness levels where capacity actually binds
STRATEGIES = ["S1", "S2", "S3"]
RUN_S4 = False      # set True to also run the slow convex-program strategy (several hours)

# ----------------------------------------------------------------- paths (do not need editing)
HERE = os.path.dirname(os.path.abspath(__file__))        # .../04_Code/evhc
PAPER = os.path.dirname(os.path.dirname(HERE))           # .../P1_EV_Hosting_Capacity
FIGURES = os.path.join(PAPER, "02_Documents", "figures")
os.chdir(HERE)                                            # so runs/ and scripts/ resolve
sys.path.insert(0, HERE)                                  # so `import evhc` works without PYTHONPATH


def preflight() -> bool:
    """Check the interpreter and the packages before starting a 45-minute run.

    Failing here with a clear message is much kinder than failing forty minutes in, or failing
    at import with a message about the `|` operator that says nothing about the real cause.
    """
    problems = []

    if sys.version_info < (3, 10):
        v = f"{sys.version_info[0]}.{sys.version_info[1]}"
        problems.append(
            f"Python {v} is too old. pandapower, numpy, scipy and matplotlib all require 3.10\n"
            f"    or newer, so the packages this project needs cannot be installed on it.\n"
            f"    Interpreter in use: {sys.executable}\n"
            f"    Fix: in PyCharm go to Settings, Project, Python Interpreter, Add Interpreter,\n"
            f"    Add Local Interpreter, Virtualenv. Set Base interpreter to Python 3.11 or 3.12\n"
            f"    (PyCharm can download one for you), then run: pip install -r requirements.txt")

    missing = []
    for mod in ("numpy", "pandas", "scipy", "pandapower", "cvxpy", "matplotlib"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing and not problems:
        problems.append(
            f"These packages are not installed in the interpreter being used: {', '.join(missing)}\n"
            f"    Interpreter in use: {sys.executable}\n"
            f"    Fix: open PyCharm's own Terminal tab and run:  pip install -r requirements.txt\n"
            f"    Use PyCharm's terminal, not a separate one, so it installs into the right place.")

    if problems:
        print("\n" + "=" * 78)
        print("  CANNOT START")
        print("=" * 78)
        for p in problems:
            print(f"\n  {p}")
        print("\n" + "=" * 78 + "\n")
        return False
    return True


def banner(n: int, total: int, title: str) -> None:
    print(f"\n{'=' * 78}\n  STEP {n} of {total}: {title}\n{'=' * 78}", flush=True)


def run(cmd: list[str], label: str) -> bool:
    """Run a command with this file's directory on PYTHONPATH. True if it succeeded."""
    env = dict(os.environ, PYTHONPATH=HERE)
    print(f"  $ {' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    result = subprocess.run([sys.executable] + cmd, env=env)
    mins = (time.time() - t0) / 60
    if result.returncode == 0:
        print(f"\n  {label} finished in {mins:.1f} min", flush=True)
        return True
    print(f"\n  {label} FAILED after {mins:.1f} min (exit {result.returncode})", flush=True)
    if result.returncode < 0 or result.returncode == 1:
        print("  If this looks like a memory problem, lower JOBS at the top of this file to 2.",
              flush=True)
    return False


def already_done(path: str, what: str) -> bool:
    if os.path.exists(path):
        print(f"  Skipping {what}: {os.path.relpath(path, HERE)} already exists.")
        print("  Delete that folder if you want to run it again.", flush=True)
        return True
    return False


def main() -> int:
    total = 4 if RUN_S4 else 3
    print(f"Paper folder : {PAPER}")
    print(f"Feeder       : {FEEDER}, {DAYS} days, {SEEDS} seeds, {JOBS} workers")
    print(f"Figures go to: {FIGURES}")
    print(f"Python       : {sys.version.split()[0]} at {sys.executable}")

    if not preflight():
        return 1

    ok = True

    # ---- 1. the attack grid -----------------------------------------------------------
    banner(1, total, "E4 attack grid on the headline feeder (about 45 min)")
    out_e4 = os.path.join("runs", "E4_village")
    csv_e4 = os.path.join(out_e4, f"E4_{FEEDER}.csv")
    if not already_done(csv_e4, "the attack grid"):
        ok = run(["-m", "evhc.runner", "--exp", "E4", "--feeder", FEEDER,
                  "--days", str(DAYS), "--seeds", str(SEEDS), "--jobs", str(JOBS),
                  "--charger", str(CHARGER), "--strategies", *STRATEGIES,
                  "--weak", *WEAK, "--out", out_e4], "E4")
        if not ok:
            print("\nStopping: the later steps need this result.", flush=True)
            return 1

    # ---- 2. synchrony analysis --------------------------------------------------------
    banner(2, total, "Synchrony analysis (a few minutes)")
    out_sync = os.path.join(out_e4, "synchrony")
    if not already_done(os.path.join(out_sync, "peak_vs_hc.csv"), "the synchrony analysis"):
        run(["scripts/synchrony_analysis.py", "--e4", csv_e4,
             "--feeder", FEEDER, "--out", out_sync], "synchrony analysis")

    # ---- 3. figures -------------------------------------------------------------------
    banner(3, total, "Regenerate every results figure")
    os.makedirs(FIGURES, exist_ok=True)
    run(["scripts/make_figures.py", "--runs", "runs", "--feeder", FEEDER,
         "--out", FIGURES], "figures")

    # ---- 4. S4, optional --------------------------------------------------------------
    if RUN_S4:
        banner(4, total, "S4 convex-program strategy (several hours)")
        out_s4 = os.path.join("runs", "E4_village_S4")
        if not already_done(os.path.join(out_s4, f"E4_{FEEDER}.csv"), "the S4 grid"):
            run(["-m", "evhc.runner", "--exp", "E4", "--feeder", FEEDER,
                 "--days", str(DAYS), "--seeds", str(SEEDS), "--jobs", str(max(JOBS // 2, 1)),
                 "--charger", str(CHARGER), "--strategies", "S4",
                 "--weak", *WEAK, "--out", out_s4], "S4")

    print(f"\n{'=' * 78}")
    print("  DONE. Send Claude the file below and the results section can be completed:")
    print(f"    {os.path.join(HERE, csv_e4)}")
    print(f"  New figures are in: {FIGURES}")
    print(f"{'=' * 78}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
