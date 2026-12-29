"""Synchrony analysis (document 13): does one variable - the aggregate peak at a fixed
penetration - order hosting capacity across every strategy, attack and share?
Also checks whether the rho non-monotonicity survives the bootstrap intervals.

Usage: python scripts/synchrony_analysis.py --e4 runs/2026-12-18/E4_kerber1_merged.csv
"""
import argparse, os
from dataclasses import replace
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
from evhc.config import Settings
from evhc.network import Feeder
from evhc.sim import SeedContext

ap = argparse.ArgumentParser()
ap.add_argument("--e4", required=True, help="merged E4 results CSV")
ap.add_argument("--feeder", default="kerber1")
ap.add_argument("--days", type=int, default=500)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--pen", type=float, default=0.75, help="reference penetration for the peak")
ap.add_argument("--charger", type=float, default=7.4)
ap.add_argument("--alpha", type=float, default=0.05)
ap.add_argument("--out", default="runs/synchrony")
a = ap.parse_args()

e4 = pd.read_csv(a.e4)
e4 = e4[(e4.alpha == a.alpha) & (e4.charger_kw == a.charger)]

# --- 1. does the rho non-monotonicity survive the intervals?
print("=== rho non-monotonicity: 95% bootstrap intervals, rho=0.1 vs rho=0.5 ===")
rows = []
for w in sorted(e4.weakness.unique()):
    for s in ["S1", "S2", "S3"]:
        for att in ["A1", "A2", "A3", "A4"]:
            r = e4[(e4.weakness == w) & (e4.strategy == s) & (e4.attack == att)].set_index("rho")
            if not {0.1, 0.5}.issubset(r.index):
                continue
            x, y = r.loc[0.1], r.loc[0.5]
            disjoint = bool(y.hc_lo > x.hc_hi or x.hc_lo > y.hc_hi)
            higher_at_half = bool(y.hc > x.hc)
            rows.append(dict(weakness=w, strategy=s, attack=att, hc_rho01=x.hc,
                             lo01=x.hc_lo, hi01=x.hc_hi, hc_rho05=y.hc, lo05=y.hc_lo,
                             hi05=y.hc_hi, disjoint=disjoint, higher_at_rho05=higher_at_half))
mono = pd.DataFrame(rows)
real = mono[mono.disjoint & mono.higher_at_rho05]
print(f"{len(real)} of {len(mono)} comparisons: HC higher at rho=0.5 with disjoint intervals")
print(real[["weakness", "strategy", "attack", "hc_rho01", "hc_rho05"]].to_string(index=False))

# --- 2. aggregate peak at a fixed penetration, per configuration
st = replace(Settings(feeder=a.feeder, charger_kw=a.charger),
             n_days=a.days, seeds=tuple(range(a.seeds)))
f0 = Feeder(a.feeder, "W0")
ctxs = [SeedContext(f0, st, s) for s in st.seeds]
n_ev = int(round(a.pen * f0.n_homes))
combos = [("S0", None, 0.0)] + [(s, None, 0.0) for s in ["S1", "S2", "S3"]] + \
         [(s, att, r) for s in ["S1", "S2", "S3"] for att in ["A1", "A2", "A3", "A4"]
          for r in [0.1, 0.5, 1.0]]
pk = []
for s, att, r in combos:
    peaks = []
    for c in ctxs:
        ev = np.transpose(c.plan(s, att, r, n_ev), (0, 2, 1))
        agg = c.sd.base_p.sum(axis=2) + ev.sum(axis=2)
        peaks.append(float(agg.max(axis=1).mean()))
    pk.append(dict(feeder=a.feeder, kw_per_home=float(st.base.kw_per_home),
                   strategy=s, attack=att or "none", rho=r,
                   peak_kw=float(np.mean(peaks))))
pk = pd.DataFrame(pk)

m = pk.merge(e4[["strategy", "attack", "rho", "weakness", "hc"]],
             on=["strategy", "attack", "rho"])
print()
print("=== peak vs hosting capacity, all configurations ===")
corr = []
for w in sorted(m.weakness.unique()):
    d = m[m.weakness == w]
    if len(d) < 5 or d.hc.nunique() < 3:
        continue
    rs, ps = spearmanr(d.peak_kw, d.hc); rp, pp = pearsonr(d.peak_kw, d.hc)
    corr.append(dict(weakness=w, n=len(d), spearman=rs, spearman_p=ps, pearson=rp, pearson_p=pp))
    print(f"  {w}: n={len(d):2d}  Spearman={rs:+.3f} (p={ps:.1e})  Pearson={rp:+.3f} (p={pp:.1e})")

os.makedirs(a.out, exist_ok=True)
mono.to_csv(os.path.join(a.out, "rho_monotonicity.csv"), index=False)
m.to_csv(os.path.join(a.out, "peak_vs_hc.csv"), index=False)
pd.DataFrame(corr).to_csv(os.path.join(a.out, "peak_hc_correlation.csv"), index=False)
print(f"\nwritten to {a.out}/")
