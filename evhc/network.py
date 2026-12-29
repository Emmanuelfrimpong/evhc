"""Feeder model: pandapower network + weakness sweep + fast (Tier 1) and AC (Tier 2) power flow.

Tier 1 is a vectorised fixed-point solution of a balanced, radial, constant-power network:
    V = V0 - Zpath @ I,   I = conj(S / V)
with Zpath built from the tree (transformer + line impedances along shared paths).
Tier 2 is pandapower runpp. E0 (scripts/e0_validate.py) compares the two.
"""
import copy
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.toolbox as tb
from .config import WEAKNESS

FACTORIES = {
    "kerber1": pn.create_kerber_landnetz_freileitung_1,
    "kerber2": pn.create_kerber_landnetz_freileitung_2,
    "kerber_village": pn.create_kerber_dorfnetz,
    "kerber_suburban": pn.create_kerber_vorstadtnetz_kabel_1,
}

def _subtree(net, trafo_idx):
    """Return the net restricted to the LV subtree under one transformer (plus its HV bus and grid)."""
    lv = int(net.trafo.at[trafo_idx, "lv_bus"]); hv = int(net.trafo.at[trafo_idx, "hv_bus"])
    # BFS over lines from LV bus
    seen = {lv}; stack = [lv]
    adj = {}
    for _, r in net.line.iterrows():
        adj.setdefault(int(r.from_bus), []).append(int(r.to_bus)); adj.setdefault(int(r.to_bus), []).append(int(r.from_bus))
    while stack:
        b = stack.pop()
        for nb in adj.get(b, []):
            if nb not in seen:
                seen.add(nb); stack.append(nb)
    keep = seen | {hv}
    sub = tb.select_subnet(net, buses=keep, include_results=False)
    # keep only the chosen transformer
    for t in list(sub.trafo.index):
        if int(sub.trafo.at[t, "lv_bus"]) != lv:
            sub.trafo.drop(t, inplace=True)
    return sub

class Feeder:
    """A weakened benchmark feeder with Tier 1 and Tier 2 solvers."""

    def __init__(self, name="kerber1", weakness="W0", bg_voltage=1.0, trafo_index=None):
        if isinstance(weakness, str):
            w = WEAKNESS[weakness]; self.k_z, self.k_s, self.weak_name = w.k_z, w.k_s, w.name
        else:
            self.k_z, self.k_s = weakness; self.weak_name = f"kz{self.k_z}_ks{self.k_s}"
        self.name, self.bg = name, float(bg_voltage)
        net = FACTORIES[name]()
        if len(net.trafo) > 1 and trafo_index is not None:
            net = _subtree(net, trafo_index)
        net.line["r_ohm_per_km"] *= self.k_z
        net.line["x_ohm_per_km"] *= self.k_z
        net.trafo["sn_mva"] *= self.k_s
        net.ext_grid["vm_pu"] = self.bg
        self.net = net
        self._build_tier1()

    # ------------------------------------------------------------------ Tier 1 structure
    def _build_tier1(self):
        net = self.net
        lv = int(net.trafo.iloc[0]["lv_bus"]); hv = int(net.trafo.iloc[0]["hv_bus"])
        self.root = lv
        # tree by BFS from LV root over lines
        adj = {}
        for li, r in net.line.iterrows():
            adj.setdefault(int(r.from_bus), []).append((int(r.to_bus), li))
            adj.setdefault(int(r.to_bus), []).append((int(r.from_bus), li))
        order = [lv]; parent = {lv: None}; edge_of = {lv: "trafo"}
        i = 0
        while i < len(order):
            b = order[i]; i += 1
            for nb, li in adj.get(b, []):
                if nb not in parent and nb != hv:
                    parent[nb] = b; edge_of[nb] = li; order.append(nb)
        self.buses = order; self.nb = len(order)
        idx = {b: k for k, b in enumerate(order)}; self.bus_pos = idx
        vn = float(net.bus.at[lv, "vn_kv"]); self.vn = vn
        # edge impedances (ohm), one edge per bus (edge feeding the bus from its parent)
        z = np.zeros(self.nb, complex); self.edge_line = [None] * self.nb
        tr = net.trafo.iloc[0]
        zb = vn ** 2 / float(tr.sn_mva)
        zt = float(tr.vk_percent) / 100 * zb; rt = float(tr.vkr_percent) / 100 * zb
        z[0] = (rt + 1j * np.sqrt(max(zt ** 2 - rt ** 2, 0))) / int(tr.parallel)
        for b in order[1:]:
            li = edge_of[b]; ln = net.line.loc[li]
            z[idx[b]] = (ln.r_ohm_per_km + 1j * ln.x_ohm_per_km) * ln.length_km / ln.parallel
            self.edge_line[idx[b]] = li
        # path-membership matrix A[j, e] = 1 if edge e lies on path from root to bus j
        A = np.zeros((self.nb, self.nb))
        for b in order:
            j = idx[b]; cur = b
            while cur is not None:
                A[j, idx[cur]] = 1.0
                cur = parent[cur]
        self.A = A
        self.Zpath = A @ np.diag(z) @ A.T
        self.line_imax_ka = np.array([np.inf if self.edge_line[k] is None else
            net.line.at[self.edge_line[k], "max_i_ka"] * net.line.at[self.edge_line[k], "parallel"] * net.line.at[self.edge_line[k], "df"]
            for k in range(self.nb)])
        self.sn_trafo = float(tr.sn_mva) * int(tr.parallel)
        # homes (loads) in the tree
        self.loads = net.load[net.load.bus.isin(order)].copy()
        self.n_homes = len(self.loads)
        self.home_bus_pos = np.array([idx[int(b)] for b in self.loads.bus])
        self.design_p_kw = self.loads.p_mw.values * 1000.0
        self.design_q_kvar = self.loads.q_mvar.values * 1000.0
        self.H2B = np.zeros((self.n_homes, self.nb)); self.H2B[np.arange(self.n_homes), self.home_bus_pos] = 1.0
        # open-circuit LV voltage (pu on vn): from a no-load AC run
        n0 = copy.deepcopy(net); n0.load["p_mw"] = 0.0; n0.load["q_mvar"] = 0.0
        pp.runpp(n0, numba=False)
        self.v0_pu = float(n0.res_bus.at[lv, "vm_pu"])

    # ------------------------------------------------------------------ Tier 1 solve
    def tier1(self, p_kw, q_kvar, iters=8):
        """p_kw, q_kvar: (M, nbus) bus loads in kW/kvar (positive = consumption).
        Returns dict of per-snapshot arrays: vmin, vmax (pu), line_load (max %), trafo_load (%)."""
        S = (p_kw + 1j * q_kvar) / 1000.0                      # MVA
        V0 = self.v0_pu * self.vn
        V = np.full(S.shape, V0, complex)
        Zt = self.Zpath.T
        for _ in range(iters):
            I = np.conj(S / V)                                  # kA (line-line convention)
            Vn = V0 - I @ Zt
            if np.max(np.abs(Vn - V)) < 1e-9:
                V = Vn; break
            V = Vn
        I = np.conj(S / V)
        vm = np.abs(V) / self.vn
        edge_I = np.abs(I @ self.A) / np.sqrt(3)                # (M, nb) phase current per edge, kA
        with np.errstate(divide="ignore", invalid="ignore"):
            line_load = 100 * edge_I[:, 1:] / self.line_imax_ka[1:]
        root_I = np.abs(I.sum(axis=1))                          # kA (line-line convention)
        return {"vmin": vm.min(1), "vmax": vm.max(1),
                "line_load": line_load.max(1) if line_load.shape[1] else np.zeros(len(vm)),
                "trafo_load": 100 * root_I * self.vn / self.sn_trafo, "vm": vm}

    # ------------------------------------------------------------------ Tier 2 (pandapower AC)
    def tier2(self, p_kw_home, q_kvar_home):
        """p_kw_home: (M, n_homes). Runs pandapower AC for each snapshot. Returns same keys as tier1."""
        net = copy.deepcopy(self.net)
        li = list(self.loads.index)
        out = {k: [] for k in ("vmin", "vmax", "line_load", "trafo_load")}
        for m in range(p_kw_home.shape[0]):
            net.load.loc[li, "p_mw"] = p_kw_home[m] / 1000.0
            net.load.loc[li, "q_mvar"] = q_kvar_home[m] / 1000.0
            pp.runpp(net, numba=False, init="results" if m else "auto")
            vm = net.res_bus.loc[self.buses, "vm_pu"].values
            out["vmin"].append(vm.min()); out["vmax"].append(vm.max())
            out["line_load"].append(net.res_line.loading_percent.max() if len(net.res_line) else 0.0)
            out["trafo_load"].append(net.res_trafo.loading_percent.max())
        return {k: np.array(v) for k, v in out.items()}

    def bus_loads(self, p_home, q_home):
        """(.., n_homes) -> (.., nbus)"""
        return p_home @ self.H2B, q_home @ self.H2B
