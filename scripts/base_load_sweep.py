"""E3 base-load axis: hosting capacity vs household peak demand (kW per home).
Sweeps the Ghanaian household peak range implied by Sakah et al. (2019)."""
import argparse, json, os
from dataclasses import replace
import numpy as np, pandas as pd
from evhc.config import Settings, WEAKNESS
from evhc.network import Feeder
from evhc.sim import SeedContext
from evhc.stats import bootstrap_hc

ap = argparse.ArgumentParser()
ap.add_argument("--feeder", default="kerber1")
ap.add_argument("--days", type=int, default=500)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--kw", nargs="*", type=float, default=[0.5, 1.0, 2.0, 3.2, 4.0])
ap.add_argument("--strategies", nargs="*", default=["S0", "S1", "S2", "S3"])
ap.add_argument("--charger", type=float, default=7.4)
ap.add_argument("--out", default="runs/base_load_sweep")
a = ap.parse_args()

rows = []
for kw in a.kw:
    st = replace(Settings(feeder=a.feeder, n_days=a.days, seeds=tuple(range(a.seeds)),
                          charger_kw=a.charger),
                 base=replace(Settings().base, kw_per_home=kw))
    ctxs = [SeedContext(Feeder(a.feeder, "W0", st.bg_voltage), st, sd) for sd in st.seeds]
    frac = ctxs[0].frac
    for wname in WEAKNESS:
        f = Feeder(a.feeder, wname, st.bg_voltage)
        for s in a.strategies:
            vs = np.stack([c.evaluate(f, s, None, 0.0, tier=1)[0] for c in ctxs])
            for al in st.alpha:
                pt, lo, hi, _ = bootstrap_hc(vs, frac, al, B=500)
                rows.append(dict(feeder=a.feeder, kw_per_home=kw, weakness=wname,
                                 strategy=s, alpha=al, hc=pt, hc_lo=lo, hc_hi=hi,
                                 p0_violation=float(np.median(vs[:, :, 0].mean(axis=1))),
                                 charger_kw=a.charger, n_days=a.days, n_seeds=a.seeds))
        print(f"  {kw} kW/home  {wname}  done", flush=True)
os.makedirs(a.out, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, f"base_load_sweep_{a.feeder}.csv"), index=False)
print()
print(df[df.alpha == 0.05].pivot_table(index=["kw_per_home", "strategy"], columns="weakness", values="hc").round(3).to_string())
