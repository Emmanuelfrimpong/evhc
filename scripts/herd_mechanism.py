"""Mechanism test (document 13 section 2): does a partial attack break up the herd that a
fixed tariff window creates? Reports the mean daily aggregate peak by attack and share."""
import argparse
from dataclasses import replace
import numpy as np
from evhc.config import Settings
from evhc.network import Feeder
from evhc.sim import SeedContext

ap = argparse.ArgumentParser()
ap.add_argument("--feeder", default="kerber1"); ap.add_argument("--strategy", default="S1")
ap.add_argument("--days", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pen", type=float, default=0.75)
a = ap.parse_args()

st = replace(Settings(feeder=a.feeder), n_days=a.days, seeds=(a.seed,))
f0 = Feeder(a.feeder, "W0"); c = SeedContext(f0, st, a.seed)
n_ev = int(round(a.pen * f0.n_homes))
print(f"{a.strategy}, {n_ev} of {f0.n_homes} homes with an EV, {a.days} days")
print(" attack  rho   EV peak (kW)  aggregate peak (kW)  modal peak hour")
for att in [None, "A1", "A2", "A3", "A4"]:
    for rho in ([0.0] if att is None else [0.1, 0.5, 1.0]):
        ev = np.transpose(c.plan(a.strategy, att, rho, n_ev), (0, 2, 1))
        ev_tot = ev.sum(axis=2); agg = c.sd.base_p.sum(axis=2) + ev_tot
        h = int(np.bincount(agg.argmax(axis=1), minlength=24).argmax())
        print(f"  {str(att):5} {rho:4.1f}   {ev_tot.max(axis=1).mean():9.2f}   "
              f"{agg.max(axis=1).mean():12.2f}        {(12+h)%24:02d}:00")
