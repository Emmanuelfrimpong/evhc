#!/usr/bin/env python3
"""Generate every results figure in the paper from saved run files.

One command, one figure set, no manual steps: this is what makes the reproducibility claim in
the methodology true. Each figure reads only from saved `*_viol.npz` and `*.csv` run outputs,
so re-running after a new experiment regenerates everything consistently. Figures whose input
runs are absent are skipped with a message rather than failing, so the script is usable while
the experiment grid is still being filled in.

  Figure 2  Violation probability against penetration, uncoordinated, by weakness level
  Figure 3  Hosting capacity by strategy and weakness, with bootstrap intervals
  Figure 4  Attack-loss heat maps: attack x share, per strategy            [needs E4]
  Figure 5  Sensitivity of hosting capacity to assumed household demand
  Figure 6  Hourly aggregate load on one headline case, by strategy and attack
  Figure 7  Hosting capacity against aggregate peak, all configurations    [needs E4]

Usage:
    python scripts/make_figures.py --runs runs/2026-12-22 --feeder kerber_village --out figures
"""
from __future__ import annotations
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One consistent visual language across every figure.
STRAT_LABEL = {"S0": "S0 uncoordinated", "S1": "S1 tariff window",
               "S2": "S2 staggered", "S3": "S3 valley filling",
               "S4": "S4 optimised schedule"}
STRAT_COLOUR = {"S0": "#444444", "S1": "#c0392b", "S2": "#e08214",
                "S3": "#2166ac", "S4": "#1b7837"}
ATTACK_LABEL = {"A1": "A1 window spoof", "A2": "A2 command delay",
                "A3": "A3 synchronised release", "A4": "A4 signal loss"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight"})


# ----------------------------------------------------------------- run selection
# A results directory accumulates runs from successive configurations. Mixing them silently is
# the worst failure this script could have: a figure would look fine and be wrong. (It happened
# once -- a superseded 1.0 kW/home run was glob-matched alongside the current 0.30 kW run, and
# the older values won.) Every run therefore has its configuration read from its *_meta.json
# and compared against the others; mismatches are refused, not merged.

# Settings that must agree for two runs to belong in the same figure.
CONFIG_KEYS = ("feeder", "kw_per_home", "n_days", "n_seeds", "v_min", "charger_kw")


def run_config(meta_path: str) -> dict:
    import json
    m = json.load(open(meta_path, encoding="utf-8"))
    s = m.get("settings", {})
    return {"feeder": m.get("feeder"),
            "kw_per_home": s.get("base", {}).get("kw_per_home"),
            "level": s.get("base", {}).get("level"),
            "n_days": m.get("days"),
            "n_seeds": m.get("seeds"),
            "v_min": s.get("limits", {}).get("v_min")}


def consistent_runs(runs: str, exp: str, feeder: str, suffix: str):
    """Paths for an experiment whose configurations agree, newest configuration wins.

    Returns (paths, config). Chunks of one grid (run in parts) share a configuration and are
    all returned; runs from an earlier configuration are dropped with a message.
    """
    hits = sorted(glob.glob(os.path.join(runs, "**", f"{exp}_{feeder}{suffix}"), recursive=True),
                  key=os.path.getmtime)
    if not hits:
        return [], None
    groups: dict[tuple, list] = {}
    for h in hits:
        meta = h.replace(suffix, "_meta.json")
        cfg = run_config(meta) if os.path.exists(meta) else {"feeder": feeder}
        groups.setdefault(tuple(sorted(cfg.items(), key=lambda kv: kv[0])), []).append(h)
    if len(groups) > 1:
        newest = max(groups, key=lambda k: max(os.path.getmtime(p) for p in groups[k]))
        for k, paths in groups.items():
            if k is not newest:
                cfg = dict(k)
                print(f"    ignoring {len(paths)} superseded {exp} run(s) "
                      f"(kw_per_home={cfg.get('kw_per_home')}, days={cfg.get('n_days')})")
        return groups[newest], dict(newest)
    only = next(iter(groups))
    return groups[only], dict(only)


def load_csvs(runs: str, exp: str, feeder: str) -> pd.DataFrame | None:
    """All CSV chunks for one configuration of an experiment, concatenated."""
    paths, _ = consistent_runs(runs, exp, feeder, ".csv")
    if not paths:
        return None
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).drop_duplicates()


def load_npzs(runs: str, exp: str, feeder: str):
    """Merge violation arrays across chunks of one configuration of an experiment."""
    paths, _ = consistent_runs(runs, exp, feeder, "_viol.npz")
    if not paths:
        return None, None
    store, frac = {}, None
    for p in paths:
        z = np.load(p)
        frac = z["frac"]
        for k in z.files:
            if k != "frac":
                store[k] = z[k]
    return store, frac


def weak_order(labels) -> list:
    return sorted(labels, key=lambda w: int(w[1:]))


def save(fig, out: str, name: str):
    path = os.path.join(out, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# ----------------------------------------------------------------- figures
def fig2_violation_curves(runs, feeder, out, alpha):
    store, frac = load_npzs(runs, "E1", feeder)
    if not store:
        print("  Figure 2 skipped: no E1 run found")
        return
    keys = {k.split("|")[2]: k for k in store if "|S0|" in k and "P7.4" in k}
    if not keys:
        print("  Figure 2 skipped: no 7.4 kW S0 cells in E1")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cmap = plt.get_cmap("viridis")
    levels = weak_order(keys)
    for i, w in enumerate(levels):
        p = store[keys[w]].mean(axis=(0, 1))          # over seeds and days
        ax.plot(frac * 100, p * 100, color=cmap(i / max(len(levels) - 1, 1)),
                label=w, lw=1.6)
    ax.axhline(alpha * 100, color="#c0392b", ls="--", lw=1.0)
    ax.annotate(f"risk level {alpha:.0%}", (2, alpha * 100 + 1.5),
                color="#c0392b", fontsize=8)
    ax.set_xlabel("EV penetration (% of homes)")
    ax.set_ylabel("Probability of a violating day (%)")
    ax.set_title("Violation probability under uncoordinated charging", fontsize=10)
    ax.legend(title="Weakness", frameon=False, ncol=2, fontsize=8, title_fontsize=8)
    ax.set_xlim(0, 100)
    save(fig, out, "fig2_violation_probability.png")


def fig3_hc_by_strategy(runs, feeder, out, alpha):
    # E1 and E2 are separate experiments, so their configurations must be checked against each
    # other as well as internally before their rows are combined.
    _, cfg1 = consistent_runs(runs, "E1", feeder, ".csv")
    _, cfg2 = consistent_runs(runs, "E2", feeder, ".csv")
    if cfg1 and cfg2:
        clash = {k: (cfg1.get(k), cfg2.get(k)) for k in CONFIG_KEYS
                 if k in cfg1 and k in cfg2 and cfg1.get(k) != cfg2.get(k)}
        if clash:
            print(f"  Figure 3 skipped: E1 and E2 configurations differ on {clash}")
            return
    frames = [df for df in (load_csvs(runs, "E1", feeder), load_csvs(runs, "E2", feeder))
              if df is not None]
    if not frames:
        print("  Figure 3 skipped: no E1 or E2 run found")
        return
    d = pd.concat(frames, ignore_index=True)
    d = d[(d.alpha == alpha) & (d.charger_kw == 7.4) & (d.attack == "none")]
    if d.empty:
        print("  Figure 3 skipped: no matching cells")
        return
    levels = weak_order(d.weakness.unique())
    strats = [s for s in STRAT_LABEL if s in set(d.strategy)]
    x = np.arange(len(levels))
    width = 0.8 / len(strats)
    # Wider and taller than the default: the legend sits outside the axes and each bar carries
    # its value, so the plot area needs room that a 6.4 x 3.8 canvas does not give.
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for j, s in enumerate(strats):
        sub = d[d.strategy == s].drop_duplicates("weakness").set_index("weakness")
        y = [sub.hc.get(w, np.nan) * 100 for w in levels]
        lo = [(sub.hc.get(w, np.nan) - sub.hc_lo.get(w, np.nan)) * 100 for w in levels]
        hi = [(sub.hc_hi.get(w, np.nan) - sub.hc.get(w, np.nan)) * 100 for w in levels]
        pos = x + j * width - 0.4 + width / 2
        ax.bar(pos, y, width, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)],
               capsize=2, error_kw={"lw": 0.7},
               label=STRAT_LABEL[s], color=STRAT_COLOUR[s])
        # Value on each bar, rotated so four bars per group do not collide.
        for xi, yi, hii in zip(pos, y, hi):
            if np.isfinite(yi):
                ax.text(xi, yi + (0 if not np.isfinite(hii) else hii) + 1.5, f"{yi:.0f}",
                        ha="center", va="bottom", fontsize=6.5, rotation=90, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_xlabel("Feeder weakness level")
    ax.set_ylabel("Hosting capacity (% of homes)")
    ax.set_title(f"Hosting capacity by charging strategy, {alpha:.0%} risk level", fontsize=10)
    # Legend below the axes, so it can never sit on top of a bar.
    ax.legend(frameon=False, fontsize=8, ncol=len(strats),
              loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_ylim(0, 112)
    ax.margins(x=0.02)
    save(fig, out, "fig3_hc_by_strategy.png")


def fig4_attack_loss(runs, feeder, out, alpha):
    d = load_csvs(runs, "E4", feeder)
    if d is None or d[d.attack != "none"].empty:
        print("  Figure 4 skipped: no E4 attack cells found")
        return
    d = d[(d.alpha == alpha) & (d.charger_kw == 7.4)]
    strats = [s for s in ("S1", "S2", "S3", "S4") if s in set(d.strategy)]
    levels = weak_order(d.weakness.unique())
    attacks = [a for a in ATTACK_LABEL if a in set(d.attack)]
    rhos = sorted(d[d.attack != "none"].rho.unique())
    fig, axes = plt.subplots(len(strats), len(levels),
                             figsize=(2.0 * len(levels), 1.9 * len(strats)),
                             squeeze=False, sharex=True, sharey=True)
    # Common colour scale so panels are comparable.
    vmax = 0.0
    grids = {}
    for s in strats:
        base = d[(d.strategy == s) & (d.attack == "none")].set_index("weakness").hc
        for w in levels:
            g = np.full((len(attacks), len(rhos)), np.nan)
            for i, a in enumerate(attacks):
                for j, r in enumerate(rhos):
                    cell = d[(d.strategy == s) & (d.weakness == w)
                             & (d.attack == a) & (d.rho == r)]
                    if not cell.empty and w in base.index:
                        g[i, j] = (base[w] - cell.hc.iloc[0]) * 100
            grids[(s, w)] = g
            if np.isfinite(g).any():
                vmax = max(vmax, np.nanmax(np.abs(g)))
    for si, s in enumerate(strats):
        for wi, w in enumerate(levels):
            ax = axes[si][wi]
            im = ax.imshow(grids[(s, w)], cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           aspect="auto")
            for i in range(len(attacks)):
                for j in range(len(rhos)):
                    v = grids[(s, w)][i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                                color="white" if abs(v) > vmax * 0.55 else "black")
            if si == 0:
                ax.set_title(w, fontsize=9)
            if wi == 0:
                ax.set_ylabel(STRAT_LABEL[s].split()[0], fontsize=9)
                ax.set_yticks(range(len(attacks))); ax.set_yticklabels(attacks, fontsize=7)
            if si == len(strats) - 1:
                ax.set_xticks(range(len(rhos)))
                ax.set_xticklabels([f"{int(r*100)}%" for r in rhos], fontsize=7)
    fig.suptitle("Hosting capacity lost to a compromised signal (percentage points)\n"
                 "Red: capacity lost.  Blue: capacity gained.", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.6, label="percentage points")
    save(fig, out, "fig4_attack_loss.png")


def fig5_base_load_sensitivity(runs, out, alpha):
    hits = sorted(glob.glob(os.path.join(runs, "**", "base_load_sweep_*.csv"), recursive=True))
    if not hits:
        print("  Figure 5 skipped: no base-load sweep found")
        return
    d = pd.concat([pd.read_csv(h) for h in hits], ignore_index=True).drop_duplicates()
    d = d[d.alpha == alpha]
    levels = [w for w in weak_order(d.weakness.unique())
              if d[(d.weakness == w) & (d.strategy == "S0")].hc.nunique() > 1]
    if not levels:
        print("  Figure 5 skipped: no weakness level varies over the sweep")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    # Distinct, print-safe colours. Viridis put a pale yellow line on white here, which is the
    # hardest series to read and also the one that matters most (the weakest level).
    palette = ["#4a1486", "#2166ac", "#1b7837", "#d94801", "#9e1b32", "#555555"]
    for i, w in enumerate(levels):
        sub = d[(d.weakness == w) & (d.strategy == "S0")].sort_values("kw_per_home")
        ax.plot(sub.kw_per_home, sub.hc * 100, "o-", ms=4, lw=1.7,
                color=palette[i % len(palette)], label=w)

    ax.axvspan(0.15, 0.56, color="#2166ac", alpha=0.10, zorder=0)
    ax.axvline(0.30, color="#2166ac", ls="--", lw=1.1, zorder=1)

    ax.set_xscale("log")
    # Label the ticks with the values actually swept, as plain numbers. Matplotlib's default
    # log formatter produced overlapping scientific notation such as "2 x 10^-1".
    ticks = sorted(d.kw_per_home.unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8)
    ax.xaxis.set_minor_locator(plt.NullLocator())      # no unlabelled minor ticks
    ax.set_xlim(min(ticks) * 0.85, max(ticks) * 1.18)
    ax.set_ylim(-4, 112)

    # Annotations placed in empty regions: above every series, and inside the shaded band but
    # left of the dashed line, so no data line or rule runs through the text.
    # A white backing box keeps the dashed rule and the shaded edge from running through the
    # text, whatever the data does.
    box = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.92)
    ax.annotate("0.30 kW adopted", xy=(0.30, 109), fontsize=7.5, color="#2166ac",
                ha="center", va="center", bbox=box)
    ax.annotate("published band\nfor Ghana\n(0.15 to 0.56 kW)", xy=(0.215, 42),
                fontsize=7.5, color="#2166ac", ha="center", va="center", bbox=box)

    ax.set_xlabel("Assumed after-diversity demand per home (kW, log scale)")
    ax.set_ylabel("Hosting capacity (% of homes)")
    ax.set_title("Sensitivity to the household demand assumption", fontsize=10, pad=12)
    ax.legend(title="Weakness", frameon=False, fontsize=8, title_fontsize=8,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out, "fig5_base_load_sensitivity.png")


def fig6_load_traces(feeder, out, pen, kw_per_home):
    """Why the result happens: the aggregate load shape each strategy and attack produces."""
    from dataclasses import replace
    from evhc.config import Settings
    from evhc.network import Feeder
    from evhc.sim import SeedContext
    st = replace(Settings(feeder=feeder), n_days=500, seeds=(0,))
    st = replace(st, base=replace(st.base, kw_per_home=kw_per_home))
    f0 = Feeder(feeder, "W0")
    c = SeedContext(f0, st, 0)
    n_ev = int(round(pen * f0.n_homes))
    hours = [(12 + t) % 24 for t in range(24)]
    order = np.argsort(hours)
    cases = [("S0", None, 0.0, "#444444", "-"), ("S1", None, 0.0, "#c0392b", "-"),
             ("S3", None, 0.0, "#2166ac", "-"), ("S1", "A3", 1.0, "#c0392b", "--"),
             ("S3", "A1", 1.0, "#2166ac", "--")]
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for s, att, rho, colour, ls in cases:
        ev = np.transpose(c.plan(s, att, rho, n_ev), (0, 2, 1))
        agg = (c.sd.base_p.sum(axis=2) + ev.sum(axis=2)).mean(axis=0)
        lab = STRAT_LABEL[s].split()[0] + (f" under {att}" if att else "")
        ax.plot(np.array(hours)[order], agg[order], color=colour, ls=ls, lw=1.6, label=lab)
    base_only = c.sd.base_p.sum(axis=2).mean(axis=0)
    ax.fill_between(np.array(hours)[order], 0, base_only[order], color="#cccccc",
                    alpha=0.6, label="household load only")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean aggregate feeder load (kW)")
    ax.set_title(f"Aggregate load at {pen:.0%} penetration, {feeder}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig6_load_traces.png")


def fig7_peak_vs_hc(runs, feeder, out, alpha):
    peak = sorted(glob.glob(os.path.join(runs, "**", "peak_vs_hc.csv"), recursive=True))
    if not peak:
        print("  Figure 7 skipped: run scripts/synchrony_analysis.py first")
        return
    m = pd.concat([pd.read_csv(p) for p in peak], ignore_index=True).drop_duplicates()
    if "feeder" in m.columns:
        m = m[m.feeder == feeder]
    else:
        print("  Figure 7 skipped: peak_vs_hc.csv predates feeder tagging; "
              "re-run scripts/synchrony_analysis.py")
        return
    if m.empty:
        print(f"  Figure 7 skipped: no peak_vs_hc rows for {feeder}")
        return
    levels = weak_order(m.weakness.unique())
    levels = [w for w in levels if m[m.weakness == w].hc.nunique() > 2]
    if not levels:
        print("  Figure 7 skipped: no weakness level with varying capacity")
        return
    fig, axes = plt.subplots(1, len(levels), figsize=(3.0 * len(levels), 3.2),
                             squeeze=False, sharey=True)
    for i, w in enumerate(levels):
        ax = axes[0][i]
        d = m[m.weakness == w]
        for s in [s for s in STRAT_LABEL if s in set(d.strategy)]:
            sub = d[d.strategy == s]
            ax.scatter(sub.peak_kw, sub.hc * 100, s=18, alpha=0.85,
                       color=STRAT_COLOUR[s], label=STRAT_LABEL[s].split()[0])
        if len(d) > 2:
            z = np.polyfit(d.peak_kw, d.hc * 100, 1)
            xs = np.linspace(d.peak_kw.min(), d.peak_kw.max(), 50)
            ax.plot(xs, np.polyval(z, xs), color="#888888", lw=1.0, ls="--")
            r = d.peak_kw.corr(d.hc, method="spearman")
            ax.annotate(f"Spearman {r:+.2f}", (0.04, 0.05), xycoords="axes fraction",
                        fontsize=8)
        ax.set_title(w, fontsize=9)
        ax.set_xlabel("Mean aggregate peak (kW)")
        if i == 0:
            ax.set_ylabel("Hosting capacity (% of homes)")
            ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle("One variable orders every strategy, attack and share", fontsize=10)
    save(fig, out, "fig7_peak_vs_hc.png")


VARIANT_LABEL = {
    "arr_shift_-1.5": "Arrival 1.5 h earlier", "arr_shift_+1.5": "Arrival 1.5 h later",
    "arr_spread_0.5": "Arrival spread halved", "arr_spread_1.5": "Arrival spread x1.5",
    "energy_0.75": "Session energy -25%", "energy_1.25": "Session energy +25%",
    "base_kw_0.5": "Household demand 0.5 kW", "base_kw_2.0": "Household demand 2.0 kW",
    "base_kw_3.2": "Household demand 3.2 kW", "base_kw_4.0": "Household demand 4.0 kW",
    "overnight_dwell": "Overnight dwell model", "charger_3.7": "Charger 3.7 kW",
    "charger_11": "Charger 11 kW", "vmin_0.95": "Voltage limit 0.95 p.u.",
    "vmin_0.917": "Voltage limit 0.917 p.u.", "bg_0.97": "Background voltage 0.97",
    "bg_0.95": "Background voltage 0.95", "days_200": "200 days", "days_1000": "1000 days",
}


def fig8_tornado(runs, feeder, out, alpha, weak="W4"):
    """Which inputs move hosting capacity, ranked. This is the answer to RQ3."""
    frames = [df for df in (load_csvs(runs, "E3", feeder), load_csvs(runs, "E5", feeder))
              if df is not None]
    if not frames:
        print("  Figure 8 skipped: no E3 or E5 run found")
        return
    d = pd.concat(frames, ignore_index=True)
    d = d[(d.alpha == alpha) & (d.strategy == "S0") & (d.attack == "none")
          & (d.weakness == weak)]
    if d.empty or "variant" not in d.columns:
        print(f"  Figure 8 skipped: no S0 cells at {weak}")
        return
    # The variant column carries "name|P<charger>"; the base case is the reference.
    d = d.assign(vname=d.variant.str.split("|").str[0]).drop_duplicates("vname")
    base = d[d.vname == "base"]
    if base.empty:
        print("  Figure 8 skipped: no base variant to compare against")
        return
    b = float(base.hc.iloc[0])
    rows = [(VARIANT_LABEL.get(v, v), (h - b) * 100)
            for v, h in zip(d.vname, d.hc) if v != "base"]
    if not rows:
        print("  Figure 8 skipped: only the base variant is present")
        return
    rows.sort(key=lambda r: abs(r[1]))
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(rows) + 1.6))
    colours = ["#2166ac" if v >= 0 else "#c0392b" for v in vals]
    ax.barh(range(len(rows)), vals, color=colours, height=0.68)
    ax.axvline(0, color="#333333", lw=0.9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    for i, v in enumerate(vals):
        ax.text(v + (1.2 if v >= 0 else -1.2), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.5)
    pad = max(abs(min(vals)), abs(max(vals))) * 0.22 + 2
    ax.set_xlim(min(vals) - pad, max(vals) + pad)
    ax.set_xlabel(f"Change in hosting capacity against the base case "
                  f"(percentage points, {weak}, uncoordinated)")
    ax.set_title("Which inputs move hosting capacity", fontsize=10, pad=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, "fig8_sensitivity_tornado.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="directory searched recursively for run files")
    ap.add_argument("--feeder", default="kerber_village")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--pen", type=float, default=0.60, help="penetration for the load traces")
    ap.add_argument("--kw", type=float, default=0.30, help="ADMD for the load traces")
    ap.add_argument("--tornado-weak", dest="tornado_weak", default="W4",
                    help="weakness level the sensitivity tornado is drawn at")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print(f"figures for {a.feeder} from {a.runs}/ at alpha={a.alpha:.0%}")
    fig2_violation_curves(a.runs, a.feeder, a.out, a.alpha)
    fig3_hc_by_strategy(a.runs, a.feeder, a.out, a.alpha)
    fig4_attack_loss(a.runs, a.feeder, a.out, a.alpha)
    fig5_base_load_sensitivity(a.runs, a.out, a.alpha)
    fig6_load_traces(a.feeder, a.out, a.pen, a.kw)
    fig7_peak_vs_hc(a.runs, a.feeder, a.out, a.alpha)
    fig8_tornado(a.runs, a.feeder, a.out, a.alpha, a.tornado_weak)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
