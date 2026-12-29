# evhc: EV hosting capacity under a compromised coordination signal

Simulation code for the paper *Hosting Capacity Under Attack: How Much Coordinated EV Charging
Can a Weak Low-Voltage Network Host When the Coordination Signal Is Compromised?*

For each feeder, weakness level, charger power, charging strategy and attack, the package
estimates the **hosting capacity**: the largest share of homes owning an electric vehicle for
which the probability of a voltage, line or transformer violation on a given day stays below a
stated risk level (1%, 5% or 10%).

## Study settings as published

These are the values in `evhc/config.py` and the ones every number in the paper uses. Earlier
settings are described at the end of this file.

| Setting | Value |
| --- | --- |
| Headline feeder | `kerber_village` (dorfnetz, 57 homes) |
| Second feeder | `kerber1` (landnetz, 13 homes) |
| Household base load | after-diversity maximum demand of **0.30 kW per home** |
| Charger power | 7.4 kW headline; 3.7 and 11 kW also run |
| Weakness levels | W0 to W6 (seven levels) |
| Monte Carlo | 500 days, 10 seeds, common random numbers |
| Risk levels | 1%, 5% and 10%; **5% carries every headline figure** |
| Limits | 0.90 to 1.10 p.u. voltage, 100% line and transformer loading |

The weakness sweep multiplies line impedance by `k_z` and the transformer rating by `k_s`:

| Level | W0 | W1 | W2 | W3 | W4 | W5 | W6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `k_z` | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 4.0 | 5.0 |
| `k_s` | 1.0 | 1.0 | 0.8 | 0.65 | 0.5 | 0.35 | 0.25 |

W6 is the last level the linear solver supports; its error grows by more than a factor of ten
from W5. Line lengths of real Ghanaian feeders are unknown, so the ladder is anchored on the
roughly 1 kVA per customer reported by the Electricity Company of Ghana rather than on measured
impedances.

## Requirements

**Python 3.10 or newer.** pandapower, numpy, scipy and matplotlib all require it. On Python 3.9
the install fails or pulls in versions too old to work. Python 3.12 is the version used for the
published runs; numpy and scipy wheels reach 3.13, so 3.14 may not install cleanly.

## Install and check (about 5 minutes)

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
pytest -q tests
```

You should see `8 passed`.

## Reproducing the paper

Every result in the paper comes from the CSV files already in `runs/`. To rebuild the figures
from them without re-running anything:

```
python scripts/make_figures.py --runs runs --feeder kerber_village --out figures
```

`make_figures.py` reads the `*_meta.json` beside each CSV, groups runs by configuration, keeps
the newest configuration and prints how many superseded runs it ignored. This guard exists
because an earlier version of the figures silently mixed a superseded run into Figure 3 and
produced plausible but wrong values. Do not remove it.

To re-run the experiments from scratch:

```
python run_simulation_complete.py
```

This took **34.8 hours** on a 2024 laptop. `run_remaining.py` does a smaller subset and skips
any step whose output already exists.

## Running a single experiment by hand

Keep comments on their own lines. Do not paste a `#` comment onto the end of a command in zsh:
characters such as `(` and `)` inside it are treated as a glob and the shell refuses the line
with `no matches found`.

```
# validation of the fast solver against AC power flow
python scripts/e0_validate.py --feeder kerber_village

# baseline capacity, three charger powers
python -m evhc.runner --exp E1 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E1

# coordination, strategies S1 to S4
python -m evhc.runner --exp E2 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E2

# one-at-a-time sensitivity
python -m evhc.runner --exp E3 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E3

# attacks A1 to A4 at 10, 50 and 100 per cent
python -m evhc.runner --exp E4 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E4

# robustness: sample size, voltage limit, supply voltage
python -m evhc.runner --exp E5 --feeder kerber_village --days 500 --seeds 10 --jobs 4 --out runs/E5
```

Useful flags: `--strategies S1 S2 S3` skips S4, which is by far the slowest. `--attacks A1`
runs one attack model, which splits a long E4 grid into pieces. `--weak W3 W4` limits the
weakness levels. `--jobs 2` halves the memory needed; four workers on the 57-home feeder can
exceed 3 GB and fail with `BrokenProcessPool`.

## Layout

| File | Role |
| --- | --- |
| `evhc/config.py` | Every assumption in one place: limits, EV model, base load, tariff, weakness levels W0 to W6 |
| `evhc/network.py` | pandapower feeder, weakness sweep, Tier 1 (fast, vectorised) and Tier 2 (AC) power flow |
| `evhc/loads.py` | Base load from the ECG day library; EV arrival, dwell and energy; all random draws per seed |
| `evhc/strategies.py` | Charging strategies S0 to S4 and attacks A1 to A4 |
| `evhc/sim.py` | Violation matrix (days x penetration) for one configuration |
| `evhc/stats.py` | Hosting capacity, bootstrap intervals over days, paired differences |
| `evhc/runner.py` | Experiments E1 to E5, CSV output and compressed violation arrays |
| `evhc/report.py` | Coordination gain, attack loss, early figures |
| `scripts/e0_validate.py` | Tier 1 against Tier 2 (experiment E0) |
| `scripts/make_figures.py` | Every figure in the paper, with the configuration-consistency guard |
| `scripts/base_load_sweep.py` | The household-demand axis of E3 |
| `scripts/synchrony_analysis.py` | Aggregate peak against hosting capacity; attack-share monotonicity |
| `scripts/herd_mechanism.py` | Mean daily aggregate peak by attack and share |
| `scripts/timing.py` | Tier 1 and Tier 2 cost per snapshot |
| `run_simulation_complete.py` | The full set of published runs, in order |
| `run_remaining.py` | A smaller subset; skips completed steps |
| `data/ecg_day_library.csv` | 3,094 measured ECG feeder-days, **normalised shapes only**, no absolute demand |
| `data/utrecht_sessions.csv` | Charging session energy and dwell time |

## Modelling conventions (read before quoting numbers)

- One simulated day is 24 hourly steps from **12:00 to 12:00**, so evening arrivals and morning
  departures fall inside one day. A day's base load comes from one ECG feeder-day.
- Ownership sets are nested (rank order per seed). Penetration levels run from no owners to all
  homes, at most 21 levels.
- Hosting capacity is read from the full violation-probability curve by first crossing with
  linear interpolation, not by bisection alone, because Tier 1 is cheap enough to evaluate every
  level.
- Attacks act on the signal reaching a fraction rho of owners, a fixed random draw per home,
  nested in rho. S0 follows no signal and is never attacked. At rho = 0 every attack reproduces
  the unattacked result exactly, and at rho = 1 signal loss reproduces S0 exactly. Both are
  tested.
- S3 (greedy valley filling) and S4 (convex peak minimisation) have perfect knowledge of the
  coming day. They bound the benefit of coordination from above; they are not deployable
  controllers.
- Tier 1 is a balanced single-phase radial model. Against pandapower AC across both feeders and
  all seven weakness levels it agrees to **2.3e-05 p.u.** on voltage and **0.95 percentage
  points** on transformer loading, with 600 of 600 snapshots converging at every level. Tier 1
  costs about 3.7 microseconds per snapshot against about 23 milliseconds for Tier 2.

## What is in `runs/`

`runs/` holds the saved results tables. Not all of them are current: the directories dated
2026-12-18, and `results_pilot/`, predate the base-load and feeder decisions of 22 December 2026
and are kept only for provenance. See `runs/README.md` before quoting any figure from them.

## Superseded settings

Three assumptions changed during the study and the paper reports only the final values.

1. **Base load.** Early runs used `BaseLoad.level = 0.4`, meaning 0.4 times the Kerber benchmark
   design load of 8 kW per home, so 3.2 kW. That is an individual design figure, not an
   after-diversity one, and at that level the feeder hosts no vehicles at all at W4. It was
   replaced by `kw_per_home = 0.30`, an after-diversity maximum demand derived from Ghanaian
   measurements. `level` is retained only so earlier runs can be reproduced.
2. **Weakness ladder.** W5 and W6 were added so that the sweep reaches the roughly 1 kVA per
   customer that the Electricity Company of Ghana reports.
3. **Headline feeder.** `kerber1` (13 homes) was the pilot feeder. It is too small for a study
   whose mechanism is load diversity, so `kerber_village` (57 homes) became the headline feeder
   and `kerber1` the second.

## Data and licence

The ECG load data are used under permission granted for this study. The derived day library
distributed here contains normalised day shapes only, with no absolute demand and no customer
information. The code is released under the MIT licence; see `LICENSE`.
