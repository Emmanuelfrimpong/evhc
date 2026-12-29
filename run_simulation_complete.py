#!/usr/bin/env python3
"""Finish every outstanding experiment for paper P1. Run this overnight.

Right-click in PyCharm and choose Run, or `python run_simulation_complete.py`. It works out its
own location, so no working directory or PYTHONPATH is needed.

Steps run in descending order of value, so stopping early costs you the least important thing:

  1. E3, sensitivity          ~3.1 h   Answers RQ3. Produces the tornado chart.
  2. E5, robustness           ~1.7 h   Voltage limit, background voltage, day count, resolution.
  3. S4 in E2                 ~0.8 h   Completes the strategy comparison.
  4. S4 in E4                 ~5.0 h   S4's attack response. The one to drop if time is short.
  5. Figures                  ~1 min   Regenerates everything from whatever now exists.

Total about 10.6 hours with four workers. Each step is skipped if its output already exists,
so an interrupted run picks up where it stopped. Delete a folder under runs/ to redo a step.

The estimates come from measured per-configuration cost on the 57-home feeder: about 1.2 min
for an uncoordinated or tariff-window configuration, 1.5 for valley filling, and 23.1 for the
convex program, which is why S4 dominates the total.

Set SKIP_S4_ATTACKS = True to drop step 4 and finish in about 5.6 hours.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

# ----------------------------------------------------------------- settings you may change
JOBS = 4                    # lower to 2 if the machine has under 8 GB of RAM
DAYS = 500
SEEDS = 10
FEEDER = "kerber_village"
CHARGER = 7.4
SKIP_S4_ATTACKS = False     # True drops the 5-hour step and saves most of the night

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(os.path.dirname(HERE))
FIGURES = os.path.join(PAPER, "02_Documents", "figures")
os.chdir(HERE)
sys.path.insert(0, HERE)


def preflight() -> bool:
    if sys.version_info[:2] < (3, 10):
        print(f"\nPython {sys.version_info[0]}.{sys.version_info[1]} is too old; 3.10 or newer "
              f"is required.\nInterpreter: {sys.executable}\n")
        return False
    missing = [m for m in ("numpy", "pandas", "scipy", "pandapower", "cvxpy", "matplotlib")
               if not _importable(m)]
    if missing:
        print(f"\nNot installed in {sys.executable}:\n  {', '.join(missing)}\n"
              f"Run `pip install -r requirements.txt` in PyCharm's own terminal.\n")
        return False
    return True


def _importable(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def run(cmd: list[str], label: str, estimate_h: float) -> bool:
    env = dict(os.environ, PYTHONPATH=HERE)
    print(f"  estimated {estimate_h:.1f} h")
    print(f"  $ {' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    rc = subprocess.run([sys.executable] + cmd, env=env).returncode
    h = (time.time() - t0) / 3600
    print(f"\n  {label} {'finished' if rc == 0 else 'FAILED'} after {h:.1f} h", flush=True)
    if rc != 0:
        print("  If this looks like memory, lower JOBS at the top of this file to 2.", flush=True)
    return rc == 0


def done(path: str, what: str) -> bool:
    if os.path.exists(path):
        print(f"  Already done: {os.path.relpath(path, HERE)}")
        print(f"  Delete that folder to run {what} again.", flush=True)
        return True
    return False


def banner(n: int, total: int, title: str) -> None:
    print(f"\n{'=' * 78}\n  STEP {n} of {total}: {title}\n{'=' * 78}", flush=True)


def main() -> int:
    print(f"Paper  : {PAPER}")
    print(f"Feeder : {FEEDER}, {DAYS} days, {SEEDS} seeds, {JOBS} workers")
    print(f"Python : {sys.version.split()[0]}")
    if not preflight():
        return 1
    total = 4 if SKIP_S4_ATTACKS else 5
    started = time.time()

    common = ["--feeder", FEEDER, "--days", str(DAYS), "--seeds", str(SEEDS),
              "--jobs", str(JOBS), "--charger", str(CHARGER)]

    # 1. sensitivity, the experiment that answers RQ3
    banner(1, total, "E3 sensitivity: arrival, energy, dwell, base load, charger power")
    out = "runs/E3_village"
    if not done(os.path.join(out, f"E3_{FEEDER}.csv"), "E3"):
        run(["-m", "evhc.runner", "--exp", "E3"] + common + ["--out", out], "E3", 3.1)

    # 2. robustness
    banner(2, total, "E5 robustness: voltage limit, background voltage, day count")
    out = "runs/E5_village"
    if not done(os.path.join(out, f"E5_{FEEDER}.csv"), "E5"):
        run(["-m", "evhc.runner", "--exp", "E5"] + common + ["--out", out], "E5", 1.7)

    # 3. the convex program, unattacked: completes the strategy comparison
    banner(3, total, "S4 in E2: the convex-program strategy with an honest signal")
    out = "runs/E2_village_S4"
    if not done(os.path.join(out, f"E2_{FEEDER}.csv"), "E2 with S4"):
        run(["-m", "evhc.runner", "--exp", "E2"] + common +
            ["--strategies", "S4", "--out", out], "E2 S4", 0.8)

    # 4. the convex program under attack: the expensive one
    if not SKIP_S4_ATTACKS:
        banner(4, total, "S4 in E4: the convex-program strategy under attack")
        out = "runs/E4_village_S4"
        if not done(os.path.join(out, f"E4_{FEEDER}.csv"), "E4 with S4"):
            run(["-m", "evhc.runner", "--exp", "E4"] + common +
                ["--strategies", "S4", "--weak", "W3", "W4", "W5", "W6", "--out", out],
                "E4 S4", 5.0)

    # 5. figures, from whatever exists now
    banner(total, total, "Regenerate every figure")
    os.makedirs(FIGURES, exist_ok=True)
    run(["scripts/make_figures.py", "--runs", "runs", "--feeder", FEEDER,
         "--out", FIGURES], "figures", 0.02)

    print(f"\n{'=' * 78}")
    print(f"  ALL DONE in {(time.time() - started) / 3600:.1f} h")
    print("  Results are under runs/. Figures are in 02_Documents/figures.")
    print("  Send Claude the contents of runs/ and the write-up can be completed.")
    print(f"{'=' * 78}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
