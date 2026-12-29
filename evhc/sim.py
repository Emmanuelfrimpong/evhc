"""Simulation core: violation matrix (days x penetration levels) for one feeder / strategy / attack."""
import numpy as np
from .config import HOURS, Settings
from .loads import make_seed_data
from .strategies import (build_plan, apply_attack, tariff_start_index)

class SeedContext:
    """Per-seed cache: random inputs plus strategy plans that do not depend on the weakness level."""
    def __init__(self, feeder, settings, seed):
        self.f, self.s, self.seed = feeder, settings, seed
        self.P = settings.charger_kw
        self.sd = make_seed_data(feeder, seed, settings.n_days, settings.ev, settings.base, self.P)
        self.base_total = self.sd.base_p.sum(axis=2)
        self.w0 = tariff_start_index(settings.tariff)
        H = feeder.n_homes
        self.levels = np.unique(np.round(np.linspace(0, H, min(H + 1, 21))).astype(int))   # numbers of EV owners (nested sets)
        self.frac = self.levels / H
        self._plans = {}

    def owners(self, n_ev):
        return self.sd.rank < n_ev

    def plan(self, strategy, attack, rho, n_ev):
        """Final EV plan (D,H,24) for the owner set at this level."""
        sd, P = self.sd, self.P
        owners = self.owners(n_ev)
        affected = owners & (sd.u_att < rho)
        key_base = (strategy, n_ev if strategy in ("S3", "S4") else -1)
        if key_base not in self._plans:
            pl = build_plan(strategy, sd, P, self.w0, owners if strategy in ("S3", "S4") else np.ones(len(owners), bool), self.base_total)
            self._plans[key_base] = pl
        pl = self._plans[key_base]
        if strategy not in ("S3", "S4"):
            pl = pl * owners[None, :, None]
        if attack in (None, "none") or rho <= 0:
            return pl
        return apply_attack(strategy, attack, pl, sd, P, owners, affected, self.w0, self.s.delay_hours, self.base_total)

    def evaluate(self, feeder, strategy, attack, rho, levels=None, tier=1):
        """Return viol (D, L) bool and dict of diagnostics, for the weakened `feeder`."""
        sd, lim = self.sd, self.s.limits
        D = sd.base_p.shape[0]
        levels = self.levels if levels is None else levels
        viol = np.zeros((D, len(levels)), bool)
        vminD = np.zeros((D, len(levels))); trafoD = np.zeros((D, len(levels)))
        binding = np.zeros((len(levels), 3))
        for li, n_ev in enumerate(levels):
            ev = self.plan(strategy, attack, rho, int(n_ev)) if n_ev > 0 else 0.0
            p_home = sd.base_p + (np.transpose(ev, (0, 2, 1)) if n_ev > 0 else 0.0)   # (D,24,H)
            M = D * HOURS
            ph = p_home.reshape(M, -1); qh = sd.base_q.reshape(M, -1)
            if tier == 1:
                r = feeder.tier1(*feeder.bus_loads(ph, qh))
            else:
                r = feeder.tier2(ph, qh)
            vlo = (r["vmin"] < lim.v_min).reshape(D, HOURS); vhi = (r["vmax"] > lim.v_max).reshape(D, HOURS)
            lin = (r["line_load"] > lim.line_max).reshape(D, HOURS); trf = (r["trafo_load"] > lim.trafo_max).reshape(D, HOURS)
            viol[:, li] = (vlo | vhi | lin | trf).any(axis=1)
            vminD[:, li] = r["vmin"].reshape(D, HOURS).min(axis=1); trafoD[:, li] = r["trafo_load"].reshape(D, HOURS).max(axis=1)
            binding[li] = [(vlo | vhi).any(axis=1).mean(), lin.any(axis=1).mean(), trf.any(axis=1).mean()]
        return viol, {"vmin_day": vminD, "trafo_peak_day": trafoD, "binding": binding}
