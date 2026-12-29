"""Base load (ECG day library) and EV session attributes. All random draws are made once per seed
(common random numbers) and reused across strategies, attacks, penetrations and weakness levels."""
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from .config import HOURS, WINDOW_START_CLOCK, clock_to_t

DATA_DIR = os.environ.get("EVHC_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))

_lib_cache = {}
def load_day_library(daytype="all"):
    """ECG feeder-day shapes, rotated to the noon-to-noon window and normalised so the median
    day-peak is 1.0. Returns array (n_days, 24)."""
    key = daytype
    if key in _lib_cache: return _lib_cache[key]
    df = pd.read_csv(os.path.join(DATA_DIR, "ecg_day_library.csv"))
    if daytype != "all":
        df = df[df.daytype.astype(str).str.lower().str.contains(daytype)]
    cols = [f"h{h:02d}" for h in range(24)]
    sh = df[cols].to_numpy(float)
    sh = np.roll(sh, -WINDOW_START_CLOCK, axis=1)       # column t <-> clock hour (12+t) % 24
    sh = sh / np.median(sh.max(axis=1))
    _lib_cache[key] = sh
    return sh

_sess_cache = {}
def load_sessions():
    if "s" in _sess_cache: return _sess_cache["s"]
    p = os.path.join(DATA_DIR, "utrecht_sessions.csv")
    if os.path.exists(p):
        s = pd.read_csv(p).to_numpy(float)              # columns: energy_kwh, dwell_h
    else:                                               # parametric fallback if the dataset is absent
        r = np.random.default_rng(12345)
        s = np.column_stack([np.exp(r.normal(np.log(12), .6, 20000)), np.exp(r.normal(np.log(8), .4, 20000))])
    _sess_cache["s"] = s
    return s

@dataclass
class SeedData:
    """Everything random for one seed. Shapes: D days, H homes."""
    seed: int
    base_p: np.ndarray      # (D, 24, H) kW
    base_q: np.ndarray      # (D, 24, H) kvar
    arr: np.ndarray         # (D, H) arrival index t (0..23)
    dep: np.ndarray         # (D, H) departure index t (exclusive)
    energy: np.ndarray      # (D, H) kWh required (feasibility-capped later)
    u_stag: np.ndarray      # (D, H) uniform for staggered start
    rank: np.ndarray        # (H,) EV-ownership order (nested sets)
    u_att: np.ndarray       # (H,) attack-affected draw; affected if u_att < rho
    peak_t: np.ndarray      # (D,) hour index of daily total base-load peak (attacker knowledge)

def _trunc_mixture(rng, shape, ev):
    n = int(np.prod(shape)); out = np.empty(n); filled = 0
    w = np.array(ev.arrival_weights); w = w / w.sum()
    while filled < n:
        m = int((n - filled) * 1.6) + 16
        comp = rng.choice(len(w), size=m, p=w)
        x = rng.normal(np.array(ev.arrival_means)[comp] + ev.arrival_shift,
                       np.array(ev.arrival_sds)[comp] * ev.arrival_spread)
        x = x[(x >= ev.arrival_lo) & (x < ev.arrival_hi)]
        k = min(len(x), n - filled); out[filled:filled + k] = x[:k]; filled += k
    return out.reshape(shape)

def make_seed_data(feeder, seed, n_days, ev, base, charger_kw):
    rng = np.random.default_rng([seed, 2026])
    D, H = n_days, feeder.n_homes
    lib = load_day_library(base.daytype)
    di = rng.integers(0, len(lib), size=D)
    shape = lib[di]                                                      # (D, 24)
    n_h = rng.lognormal(-base.sigma_hour ** 2 / 2, base.sigma_hour, (D, HOURS, H)) if base.sigma_hour > 0 else 1.0
    n_d = rng.lognormal(-base.sigma_home_day ** 2 / 2, base.sigma_home_day, (D, 1, H)) if base.sigma_home_day > 0 else 1.0
    # Per-home peak demand on a median ECG day. Absolute kW is preferred (comparable across
    # feeders); the legacy design-load multiplier is used only if kw_per_home is None.
    if getattr(base, "kw_per_home", None) is not None:
        pk = np.full((1, 1, H), float(base.kw_per_home))
    else:
        pk = feeder.design_p_kw[None, None, :] * base.level
    base_p = shape[:, :, None] * pk * n_h * n_d
    base_q = base_p * (feeder.design_q_kvar / np.maximum(feeder.design_p_kw, 1e-9))[None, None, :]
    # EV attributes
    arr_clock = _trunc_mixture(rng, (D, H), ev)
    arr = np.clip(np.floor(arr_clock - WINDOW_START_CLOCK), 0, HOURS - 1).astype(int)
    sess = load_sessions()
    si = rng.integers(0, len(sess), size=(D, H))
    energy = sess[si, 0] * ev.energy_scale
    dwell = sess[si, 1]
    cap_t = int(clock_to_t(ev.depart_cap_clock))                          # 08:00 -> t = 20
    if ev.dwell_mode == "overnight":
        dep = clock_to_t(rng.uniform(6.0, 8.0, size=(D, H))).astype(int)
    else:
        dep = (arr + np.ceil(dwell)).astype(int)
    dep = np.minimum(dep, cap_t)
    dep = np.maximum(dep, np.minimum(arr + 1, HOURS))                     # at least one hour
    u_stag = rng.random((D, H))
    rank = rng.permutation(H)
    u_att = rng.random(H)
    peak_t = base_p.sum(axis=2).argmax(axis=1)
    return SeedData(seed, base_p, base_q, arr, dep, energy, u_stag, rank, u_att, peak_t)
