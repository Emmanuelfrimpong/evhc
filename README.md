# evhc: EV hosting capacity under compromised coordination signals (paper P1)

Monte Carlo simulation of residential EV charging on weak low-voltage feeders. For each feeder, weakness level, charger power, charging strategy (S0 to S4) and attack (A1 to A4), it estimates the **hosting capacity**: the largest share of homes with an EV for which the probability of a voltage, line or transformer violation stays below a risk level (1%, 5%, 10%).

## Requirements

**Python 3.10 or newer.** pandapower, numpy, scipy and matplotlib all require it. On Python 3.9
the install will fail or pull in versions too old to work.

## Install and check (about 5 minutes)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
pytest -q tests
```

You should see `8 passed`.

## Run everything that is outstanding

One script does the remaining experiments and rebuilds every figure. In PyCharm, right-click it
and choose Run. From a terminal:

```bash
python run_remaining.py
```

It checks the interpreter and the packages first, skips any step whose output already exists,
and prints what to do next. See `HOW TO RUN.md` in the paper folder for the PyCharm setup.

## Running a single experiment by hand

Comments are on their own lines below. Do not paste a `#` comment onto the end of a command in
zsh: characters such as `(` and `)` inside it are treated as a glob pattern and the shell will
refuse the line with `no matches found`.

```bash
# baseline capacity, three charger powers
python -m evhc.runner --exp E1 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E1

# coordination, strategies S1 to S4
python -m evhc.runner --exp E2 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E2

# attacks A1 to A4 at 10, 50 and 100 per cent
python -m evhc.runner --exp E4 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E4

# one-at-a-time sensitivity, and robustness
python -m evhc.runner --exp E3 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E3
python -m evhc.runner --exp E5 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E5

# all figures, from whatever runs exist
python scripts/make_figures.py --runs runs --feeder kerber_village --out ../../02_Documents/figures
```

Useful flags: `--strategies S1 S2 S3` skips S4, which is by far the slowest. `--attacks A1`
runs one attack model, which splits a long E4 grid into pieces. `--weak W3 W4` limits the
weakness levels. `--jobs 2` halves the memory needed.

## Layout
| File | Role |
| --- | --- |
| `evhc/config.py` | All assumptions in one place (limits, EV model, base load, tariff, weakness levels W0 to W4) |
| `evhc/network.py` | pandapower feeder, weakness sweep, Tier 1 (fast, vectorised) and Tier 2 (AC) power flow |
| `evhc/loads.py` | Base load from the ECG day library; EV arrival, dwell and energy; all random draws per seed (common random numbers) |
| `evhc/strategies.py` | S0 to S4 and attacks A1 to A4 |
| `evhc/sim.py` | Violation matrix (days x penetration) for one configuration |
| `evhc/stats.py` | Hosting capacity, bootstrap CI over days, paired differences |
| `evhc/runner.py` | Experiments E1 to E5, CSV and compressed violation arrays |
| `evhc/report.py` | Coordination gain, attack loss (absolute and relative), Figures 3 and 4 |
| `scripts/e0_validate.py`, `scripts/timing.py` | Validation and timing |
| `data/ecg_day_library.csv`, `data/utrecht_sessions.csv` | Inputs (ECG library: normalised shapes only; Utrecht: energy and dwell per session) |

## Modelling conventions (read before quoting numbers)
- One simulated day is 24 hourly steps from **12:00 to 12:00**, so evening arrivals and morning departures fit one day. The base load of a day comes from one ECG feeder-day.
- Ownership sets are nested (rank order per seed); penetration levels are the number of EV owners from 0 to all homes (at most 21 levels).
- Hosting capacity is read from the full violation-probability curve (first crossing, linearly interpolated), not only by bisection, because Tier 1 is cheap enough to evaluate every level.
- Attacks act on the signal of a fraction rho of owners (a fixed random draw per home, nested in rho). S0 is never attacked. With rho = 0 every attack reproduces the unattacked result (tested).
- S3 (greedy valley filling) and S4 (convex peak minimisation) have perfect knowledge; they bound the benefit of coordination from above.
- Tier 1 is a balanced single-phase radial model; it agrees with pandapower AC to 4e-6 p.u. (voltage) and 0.5 percentage points (transformer loading) on Kerber 1 at all weakness levels (E0).

## Assumptions that still need a decision
1. **Base-load level** (`BaseLoad.level`, default 0.4 x the benchmark design load per home): the benchmark design load (8 kW per home) makes the unweakened network fail on 8% of days before any EV. The level is calibrated so that W0 starts almost violation-free and is swept in E3. It should be replaced by a Ghanaian household peak once one is available.
2. **EV session energy and dwell** come from the Utrecht workplace dataset until ACN-Data is downloaded; arrival times are modelled (evening mixture). `overnight` dwell mode is the alternative.
3. **Second feeder.** CIGRE LV loads are aggregates of many homes (for example 190 kW), so "share of homes with an EV" needs a households-per-load rule. Kerber village (57 homes) is available as the second feeder until that is decided.
4. Line lengths of real Ghanaian feeders are unknown; W0 to W4 are design choices.
