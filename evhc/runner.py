"""Experiment runner: E1 (baseline), E2 (coordination), E3 (sensitivity), E4 (attacks), E5 (robustness).
Usage: python -m evhc.runner --exp E1 --days 500 --seeds 10 --jobs 8 --out results"""
import argparse, itertools, json, os, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
import numpy as np
import pandas as pd
from .config import Settings, Limits, EVModel, BaseLoad, WEAKNESS
from .network import Feeder
from .sim import SeedContext
from .stats import bootstrap_hc, hc_seeds, hc_from_prob

STRATS = ["S1", "S2", "S3", "S4"]
ATTACKS = ["A1", "A2", "A3", "A4"]
RHOS = [0.1, 0.5, 1.0]

def settings_variants(exp, base):
    """List of (variant_name, Settings). E1, E2, E4 use one variant; E3/E5 several."""
    if exp in ("E1", "E2", "E4"):
        return [("base", base)]
    v = [("base", base)]
    if exp == "E3":
        v += [("arr_shift_-1.5", replace(base, ev=replace(base.ev, arrival_shift=-1.5))),
              ("arr_shift_+1.5", replace(base, ev=replace(base.ev, arrival_shift=1.5))),
              ("arr_spread_0.5", replace(base, ev=replace(base.ev, arrival_spread=0.5))),
              ("arr_spread_1.5", replace(base, ev=replace(base.ev, arrival_spread=1.5))),
              ("energy_0.75", replace(base, ev=replace(base.ev, energy_scale=0.75))),
              ("energy_1.25", replace(base, ev=replace(base.ev, energy_scale=1.25))),
              # Base-load axis in absolute kW per home, spanning the Ghanaian household peak
              # range implied by Sakah et al. (2019). 1.0 kW is the headline default; 3.2 kW
              # reproduces the earlier provisional setting (0.4 x Kerber's 8 kW design load).
              ("base_kw_0.5", replace(base, base=replace(base.base, kw_per_home=0.5))),
              ("base_kw_2.0", replace(base, base=replace(base.base, kw_per_home=2.0))),
              ("base_kw_3.2", replace(base, base=replace(base.base, kw_per_home=3.2))),
              ("base_kw_4.0", replace(base, base=replace(base.base, kw_per_home=4.0))),
              ("overnight_dwell", replace(base, ev=replace(base.ev, dwell_mode="overnight"))),
              ("charger_3.7", replace(base, charger_kw=3.7)), ("charger_11", replace(base, charger_kw=11.0))]
    if exp == "E5":
        v += [("vmin_0.95", replace(base, limits=replace(base.limits, v_min=0.95))),
              ("vmin_0.917", replace(base, limits=replace(base.limits, v_min=0.917))),
              ("bg_0.97", replace(base, bg_voltage=0.97)), ("bg_0.95", replace(base, bg_voltage=0.95)),
              ("days_200", replace(base, n_days=200)), ("days_1000", replace(base, n_days=1000))]
    return v

def configs_for(exp, strategies, attacks=None):
    attacks = attacks or ATTACKS
    if exp == "E1":
        return [("S0", None, 0.0)]
    if exp == "E2":
        return [("S0", None, 0.0)] + [(s, None, 0.0) for s in strategies]
    if exp == "E4":
        return [("S0", None, 0.0)] + [(s, None, 0.0) for s in strategies] + \
               [(s, a, r) for s in strategies for a in attacks for r in RHOS]
    return [("S0", None, 0.0)] + [(s, None, 0.0) for s in strategies if s in ("S1", "S3")] + \
           [(s, "A3", 1.0) for s in strategies if s in ("S1", "S3")]

def _task(args):
    exp, feeder_name, vname, st, weaklevels, strategies, tier, attacks = args
    rows = []; store = {}
    t0 = time.time()
    ctxs = [SeedContext(Feeder(feeder_name, "W0", st.bg_voltage), st, sd) for sd in st.seeds]
    frac = ctxs[0].frac
    for wname in weaklevels:
        f = Feeder(feeder_name, wname, st.bg_voltage)
        for strat, att, rho in configs_for(exp, strategies, attacks):
            vs = np.stack([c.evaluate(f, strat, att, rho, tier=tier)[0] for c in ctxs])    # (S, D, L)
            key = f"{vname}|{wname}|{strat}|{att}|{rho}"
            store[key] = vs
            for a in st.alpha:
                pt, lo, hi, _ = bootstrap_hc(vs, frac, a, B=500)
                rows.append(dict(exp=exp, variant=vname, feeder=feeder_name, weakness=wname, k_z=f.k_z, k_s=f.k_s,
                                 bg=st.bg_voltage, charger_kw=st.charger_kw, v_min=st.limits.v_min,
                                 strategy=strat, attack=att or "none", rho=rho, alpha=a,
                                 hc=pt, hc_lo=lo, hc_hi=hi, p0_violation=float(np.median(vs[:, :, 0].mean(axis=1))),
                                 n_days=st.n_days, n_seeds=len(st.seeds)))
    return rows, store, frac, time.time() - t0

def run(exp, feeder="kerber1", weak=None, strategies=None, days=500, seeds=10, jobs=1, out="results", tier=1, charger=None, bg=None, attacks=None):
    weak = weak or list(WEAKNESS)
    strategies = strategies or STRATS
    base = Settings(feeder=feeder, n_days=days, seeds=tuple(range(seeds)))
    chargers = charger or ([3.7, 7.4, 11.0] if exp in ("E1", "E2") else [7.4])
    bgs = bg or ([1.0] if exp != "E5" else [1.0])
    tasks = []
    for ch, b in itertools.product(chargers, bgs):
        for vname, st in settings_variants(exp, replace(base, charger_kw=ch, bg_voltage=b)):
            n_chunk = max(1, min(jobs, len(weak)))
            for k in range(n_chunk):
                chunk = weak[k::n_chunk]
                tasks.append((exp, feeder, f"{vname}|P{st.charger_kw}", st, chunk, strategies, tier, attacks))
    os.makedirs(out, exist_ok=True)
    allrows = []; allstore = {}
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex: res = list(ex.map(_task, tasks))
    else:
        res = [_task(t) for t in tasks]
    for rows, store, frac, dt in res:
        allrows += rows
        for k, v in store.items(): allstore[k] = v
    df = pd.DataFrame(allrows)
    csv = os.path.join(out, f"{exp}_{feeder}.csv"); df.to_csv(csv, index=False)
    np.savez_compressed(os.path.join(out, f"{exp}_{feeder}_viol.npz"), frac=frac, **allstore)
    meta = dict(exp=exp, feeder=feeder, days=days, seeds=seeds, strategies=strategies,
                attacks=attacks or ATTACKS, weakness=weak, tier=tier,
                settings=json.loads(json.dumps(asdict(base), default=str)), seconds=round(sum(r[3] for r in res), 1))
    json.dump(meta, open(os.path.join(out, f"{exp}_{feeder}_meta.json"), "w"), indent=1)
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["E1", "E2", "E3", "E4", "E5"])
    ap.add_argument("--feeder", default="kerber1"); ap.add_argument("--days", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--weak", nargs="*"); ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--tier", type=int, default=1); ap.add_argument("--out", default="results")
    ap.add_argument("--attacks", nargs="*",
                    help="attack models to run; defaults to all four. Use to split a long E4 grid "
                         "into chunks that can be merged later.")
    ap.add_argument("--charger", nargs="*", type=float,
                    help="charger powers in kW; defaults to 3.7 7.4 11 for E1/E2 and 7.4 otherwise. "
                         "Use to split a long run into chunks that can be merged later.")
    a = ap.parse_args()
    df = run(a.exp, a.feeder, a.weak, a.strategies, a.days, a.seeds, a.jobs, a.out, a.tier,
             charger=a.charger, attacks=a.attacks)
    print(df[df.alpha == 0.05].groupby(["weakness", "strategy", "attack", "rho"]).hc.median().unstack(0).round(3).head(40))

if __name__ == "__main__":
    main()
