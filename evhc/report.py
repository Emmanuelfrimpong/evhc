"""Tables and figures from saved results: coordination gain, attack loss (with paired bootstrap), figures 2-4."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .stats import paired_diff, hc_seeds

def load(out, exp, feeder):
    z = np.load(os.path.join(out, f"{exp}_{feeder}_viol.npz"))
    return pd.read_csv(os.path.join(out, f"{exp}_{feeder}.csv")), {k: z[k] for k in z.files}, z["frac"]

def tables(out, exp="E4", feeder="kerber1", alpha=0.05, variant="base|P7.4"):
    df, V, frac = load(out, exp, feeder)
    keys = [k for k in V if k != "frac" and k.startswith(variant + "|")]
    rows = []
    for k in keys:
        _, w, s, a, r = k.split("|", 1)[1].split("|") if False else (None, *k.split("|")[2:])
    # keys look like "base|P7.4|W2|S1|A3|1.0"
    parsed = {tuple(k.split("|")[2:]): k for k in keys}
    for (w, s, a, r), k in parsed.items():
        if s == "S0": continue
        k0 = parsed.get((w, "S0", "None", "0.0"))
        kn = parsed.get((w, s, "None", "0.0"))
        if a == "None":
            d, lo, hi = paired_diff(V[k], V[k0], frac, alpha)
            rows.append(dict(weakness=w, strategy=s, attack="none", rho=0.0, kind="coordination_gain", value=d, lo=lo, hi=hi))
        else:
            d, lo, hi = paired_diff(V[kn], V[k], frac, alpha)             # HC(no attack) - HC(attack)
            cg = [x for x in rows if x["weakness"] == w and x["strategy"] == s and x["kind"] == "coordination_gain"]
            rel = d / cg[0]["value"] if cg and cg[0]["value"] > 1e-9 else np.nan
            rows.append(dict(weakness=w, strategy=s, attack=a, rho=float(r), kind="attack_loss", value=d, lo=lo, hi=hi, relative=rel))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(out, f"{exp}_{feeder}_gain_loss_alpha{alpha}.csv"), index=False)
    return t

def figures(out, exp="E4", feeder="kerber1", alpha=0.05):
    df = pd.read_csv(os.path.join(out, f"{exp}_{feeder}.csv")); d = df[(df.alpha == alpha) & (df.variant.str.startswith("base"))]
    noatt = d[d.attack == "none"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for s, g in noatt.groupby("strategy"):
        g = g.sort_values("k_z"); ax.errorbar(range(len(g)), 100 * g.hc, yerr=[100 * (g.hc - g.hc_lo), 100 * (g.hc_hi - g.hc)], marker="o", capsize=3, label=s)
    ax.set_xticks(range(5)); ax.set_xticklabels(["W0", "W1", "W2", "W3", "W4"]); ax.set_ylabel(f"Hosting capacity at {int(alpha*100)}% risk (% of homes)")
    ax.set_xlabel("Feeder weakness"); ax.legend(frameon=False, ncol=3); fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_hc_by_strategy.png"), dpi=200); plt.close(fig)
    t = tables(out, exp, feeder, alpha); al = t[t.kind == "attack_loss"]
    if len(al):
        strats = [s for s in ["S1", "S2", "S3", "S4"] if (al.strategy == s).any()]
        fig, axes = plt.subplots(1, len(strats), figsize=(3.4 * len(strats), 3.2), sharey=True, squeeze=False); axes = axes[0]
        vmax = max(1.0, (al.groupby(["strategy", "attack", "rho"]).value.mean() * 100).max())
        for ax, s in zip(axes, strats):
            sub = al[al.strategy == s]
            piv = sub.groupby(["attack", "rho"]).value.mean().unstack() * 100
            im = ax.imshow(piv.values, aspect="auto", cmap="Greys", vmin=-0.2 * vmax, vmax=vmax); ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{int(c*100)}%" for c in piv.columns])
            ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index); ax.set_title(s)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i,j]:.0f}", ha="center", va="center", fontsize=8, color="white" if piv.values[i, j] > 0.55 * vmax else "black")
        fig.supxlabel("Share of chargers attacked"); fig.suptitle("Hosting-capacity loss (percentage points, mean over weakness levels)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_attack_loss.png"), dpi=200); plt.close(fig)

if __name__ == "__main__":
    out, exp, feeder = sys.argv[1], sys.argv[2], sys.argv[3]
    figures(out, exp, feeder); print("figures and tables written to", out)
