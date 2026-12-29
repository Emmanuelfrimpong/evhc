# What is in `runs/`

Saved results tables. Every figure and table in the paper is rebuilt from these by
`scripts/make_figures.py`, which reads the `*_meta.json` beside each CSV, groups runs by
configuration and keeps only the newest. **Not every directory here is current.**

## Current (the published settings)

Headline feeder `kerber_village`, after-diversity demand 0.30 kW per home, weakness W0 to W6,
500 days, 10 seeds.

| Directory | Contents |
| --- | --- |
| `2026-12-22/E0_kerber_village_W0toW6.json`, `2026-12-22/E0_kerber1_W0toW6.json` | Tier 1 against Tier 2 validation, both feeders, seven levels |
| `2026-12-22/E1_village/`, `2026-12-23/E1_village_3p7kw/`, `2026-12-23/E1_village_11kw/` | Baseline capacity, three charger powers |
| `2026-12-22/E2_kerber_village_merged.csv`, `E2_village_S4/` | Coordination strategies S1 to S4 |
| `2026-12-23/E1_kerber1/`, `2026-12-23/E2_kerber1/`, `2026-12-23/E4_kerber1/` | Second feeder |
| `E4_village/`, `E3_village/`, `E5_village/` | Attacks, sensitivity, robustness on the headline feeder |

## Superseded, kept for provenance only

**Do not quote figures from these.** They predate the decisions of 22 December 2026.

| Directory | Why superseded |
| --- | --- |
| `2026-12-18/*` | Base load at `level = 0.4` (3.2 kW per home, an individual rather than after-diversity figure); weakness only W0 to W4; headline feeder `kerber1` |
| `../results_pilot/*` | Earliest pilot, same superseded base load, `kerber1` only |

Mixing a superseded run into the current set is not hypothetical: it happened once and produced
a figure that looked plausible and was wrong. That is why the configuration guard in
`make_figures.py` exists.
