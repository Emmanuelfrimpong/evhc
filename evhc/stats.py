"""Hosting capacity, bootstrap intervals and paired differences."""
import numpy as np

def hc_from_prob(prob, frac, alpha):
    """prob: (L,) violation probability at penetration fractions `frac` (nested, increasing).
    Returns (hc_step, hc_interp). hc_step = largest level whose prob and all lower-level probs are <= alpha.
    hc_interp linearly interpolates the first crossing, giving a continuous value. 0 if level 0 already fails."""
    prob = np.asarray(prob); frac = np.asarray(frac)
    bad = prob > alpha
    if bad[0]: return 0.0, 0.0
    if not bad.any(): return float(frac[-1]), float(frac[-1])
    k = int(np.argmax(bad))                 # first violating level
    step = float(frac[k - 1])
    p0, p1 = prob[k - 1], prob[k]
    interp = float(frac[k - 1] + (alpha - p0) / (p1 - p0) * (frac[k] - frac[k - 1]))
    return step, interp

def hc_seeds(viol_seeds, frac, alpha):
    """viol_seeds: (S, D, L) bool -> array (S,) of interpolated HC."""
    return np.array([hc_from_prob(v.mean(axis=0), frac, alpha)[1] for v in viol_seeds])

def bootstrap_hc(viol_seeds, frac, alpha, B=1000, seed=0, idx=None):
    """Median over seeds of HC, 95 % bootstrap CI resampling days (independently per seed)."""
    S, D, L = viol_seeds.shape
    rng = np.random.default_rng(seed)
    if idx is None: idx = rng.integers(0, D, size=(B, D))
    meds = np.empty(B)
    for b in range(B):
        hcs = [hc_from_prob(viol_seeds[s][idx[b]].mean(axis=0), frac, alpha)[1] for s in range(S)]
        meds[b] = np.median(hcs)
    point = float(np.median(hc_seeds(viol_seeds, frac, alpha)))
    return point, float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)), meds

def paired_diff(viol_a, viol_b, frac, alpha, B=1000, seed=0):
    """HC(a) - HC(b) with a paired bootstrap (same resampled days for both)."""
    S, D, L = viol_a.shape
    rng = np.random.default_rng(seed); idx = rng.integers(0, D, size=(B, D))
    pa, _, _, ma = bootstrap_hc(viol_a, frac, alpha, B, seed, idx)
    pb, _, _, mb = bootstrap_hc(viol_b, frac, alpha, B, seed, idx)
    d = ma - mb
    return pa - pb, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
