"""Charging strategies S0-S4 and attacks A1-A4. Plans have shape (D, H, 24) in kW.
Hourly steps, noon-to-noon window. t = hour index; an EV may charge for t in [arr, dep)."""
import numpy as np
from .config import HOURS, clock_to_t

T = np.arange(HOURS)

def feasible_energy(sd, P):
    """Energy cap: an EV cannot take more than P x dwell hours."""
    return np.minimum(sd.energy, P * (sd.dep - sd.arr))

def ramp(start, dep, E, P):
    """Charge at rated power from `start` until E delivered or departure. (D,H) inputs -> (D,H,24)."""
    s = start[..., None]; d = dep[..., None]
    out = np.clip(E[..., None] - P * (T - s), 0.0, P)
    return out * ((T >= s) & (T < d))

def latest_start(dep, E, P):
    return dep - np.ceil(E / P).astype(int)

def s0(sd, P):
    return ramp(sd.arr, sd.dep, feasible_energy(sd, P), P)

def s1(sd, P, w0):
    """Time-of-use: wait for the cheap window start w0 (scalar or (D,1) index) unless the deadline forces earlier."""
    E = feasible_energy(sd, P)
    lat = np.maximum(latest_start(sd.dep, E, P), sd.arr)
    start = np.minimum(np.maximum(sd.arr, w0), lat)
    return ramp(start, sd.dep, E, P)

def s2(sd, P, w0):
    """Staggered TOU: random start between the window start and the latest feasible start."""
    E = feasible_energy(sd, P)
    lat = np.maximum(latest_start(sd.dep, E, P), sd.arr)
    lo = np.maximum(sd.arr, w0)
    span = np.maximum(lat - lo + 1, 1)
    start = np.where(lat >= lo, lo + np.floor(sd.u_stag * span).astype(int), lat)
    return ramp(start, sd.dep, E, P)

def greedy_fill(sd, P, owners, init_load, maximise=False, homes=None):
    """Central valley filling (S3). Homes are served one by one; each EV takes its lowest-load
    available hours (highest if `maximise`, used for the spoofed schedule in A1).
    init_load: (D,24) load already present. Returns plan (D,H,24)."""
    D, H = sd.arr.shape
    E = feasible_energy(sd, P)
    plan = np.zeros((D, H, HOURS)); load = init_load.copy()
    idx = np.arange(D)
    for j in (np.flatnonzero(owners) if homes is None else homes):
        avail = (T[None, :] >= sd.arr[:, j:j + 1]) & (T[None, :] < sd.dep[:, j:j + 1])
        cap = np.where(avail, P, 0.0); rem = E[:, j].copy()
        for _ in range(HOURS):
            if not (rem > 1e-9).any(): break
            sc = -load if maximise else load
            sc = np.where(cap > 1e-9, sc, np.inf)
            k = sc.argmin(axis=1)
            amt = np.minimum(cap[idx, k], rem)
            amt = np.where(np.isfinite(sc[idx, k]), amt, 0.0)
            plan[idx, j, k] += amt; load[idx, k] += amt; cap[idx, k] -= amt; rem -= amt
    return plan

_cvx_cache = {}
def _cvx_problem(n, tag):
    import cvxpy as cp
    key = (n, tag)
    if key in _cvx_cache: return _cvx_cache[key]
    B = cp.Parameter(HOURS); M = cp.Parameter((n, HOURS), nonneg=True); Ev = cp.Parameter(n, nonneg=True)
    p = cp.Variable((n, HOURS), nonneg=True); z = cp.Variable()
    tot = B + cp.sum(p, axis=0)
    cons = [p <= M, cp.sum(p, axis=1) == Ev, tot <= z]
    obj = cp.Minimize(z + 1e-3 * cp.sum_squares(tot) / 1e4)      # min peak, small flattening tie-break
    prob = cp.Problem(obj, cons); _cvx_cache[key] = (prob, B, M, Ev, p)
    return _cvx_cache[key]

def optimised(sd, P, owners):
    """S4: per day, minimise the peak aggregate load (convex program, cvxpy). Network limits are
    checked afterwards by power flow. Returns plan (D,H,24)."""
    D, H = sd.arr.shape
    E = feasible_energy(sd, P); plan = np.zeros((D, H, HOURS))
    js = np.flatnonzero(owners); n = len(js)
    if n == 0: return plan
    base_tot = sd.base_p.sum(axis=2)
    prob, B, M, Ev, p = _cvx_problem(n, "s4")
    for d in range(D):
        mask = ((T[None, :] >= sd.arr[d, js, None]) & (T[None, :] < sd.dep[d, js, None])) * P
        B.value = base_tot[d]; M.value = mask; Ev.value = np.minimum(E[d, js], mask.sum(axis=1))
        prob.solve(solver="CLARABEL")
        if p.value is None: plan[d, js] = ramp(sd.arr[d, js], sd.dep[d, js], E[d, js], P)   # solver failure: fall back to S0
        else: plan[d, js] = np.maximum(p.value, 0.0)
    return plan

# ----------------------------------------------------------------------------- attacks
def enforce_deadline(plan, dep, P):
    """Energy scheduled at or after departure is moved back to the latest earlier hours (rated power cap)."""
    D, H, _ = plan.shape
    late = (T[None, None, :] >= dep[..., None])
    over = (plan * late).sum(axis=2); plan = plan * (~late)
    for t in range(HOURS - 1, -1, -1):
        ok = (t < dep) & (over > 1e-9)
        room = np.where(ok, P - plan[:, :, t], 0.0)
        add = np.minimum(room, over); plan[:, :, t] += add; over = over - add
    return plan

def delay(plan, dep, P, hours):
    sh = np.zeros_like(plan)
    if hours < HOURS: sh[:, :, hours:] = plan[:, :, :HOURS - hours]
    return enforce_deadline(sh, dep, P)

def build_plan(strategy, sd, P, tariff_w0, owners, base_total_by_day):
    """Strategy plan for the given owner set (before attack)."""
    if strategy == "S0": pl = s0(sd, P)
    elif strategy == "S1": pl = s1(sd, P, tariff_w0)
    elif strategy == "S2": pl = s2(sd, P, tariff_w0)
    elif strategy == "S3": return greedy_fill(sd, P, owners, base_total_by_day)
    elif strategy == "S4": return optimised(sd, P, owners)
    else: raise ValueError(strategy)
    return pl * owners[None, :, None]

def apply_attack(strategy, attack, plan, sd, P, owners, affected, tariff_w0, delay_hours, base_total):
    """Replace the plan of affected chargers (bool (H,) & owners) according to the attack."""
    if attack in (None, "none") or strategy == "S0" or not affected.any():
        return plan
    aff = affected[None, :, None]
    if attack == "A4":
        att = s0(sd, P)
    elif attack == "A3":                                   # everyone starts together at the base-load peak
        E = feasible_energy(sd, P)
        start = np.maximum(sd.arr, sd.peak_t[:, None])
        start = np.minimum(start, np.maximum(sd.dep - 1, sd.arr))
        att = ramp(start, sd.dep, E, P)
    elif attack == "A2":
        att = delay(plan, sd.dep, P, delay_hours)
    elif attack == "A1":                                   # window / valley moved onto the evening peak
        if strategy in ("S1", "S2"):
            w = sd.peak_t[:, None]
            att = s1(sd, P, w) if strategy == "S1" else s2(sd, P, w)
        else:
            unaff = plan * (~aff)
            att = greedy_fill(sd, P, owners & affected, base_total + unaff.sum(axis=1), maximise=True)
            return np.where(aff, att, plan)
    else:
        raise ValueError(attack)
    return np.where(aff, att, plan)

def tariff_start_index(tariff):
    return int(clock_to_t(tariff.cheap_start_clock))
