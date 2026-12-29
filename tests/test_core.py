import numpy as np, pytest
from evhc.config import Settings, HOURS
from evhc.network import Feeder
from evhc.sim import SeedContext
from evhc.stats import hc_from_prob
from evhc import strategies as st

@pytest.fixture(scope="module")
def ctx():
    s = Settings(n_days=60, seeds=(0,)); f = Feeder("kerber1", "W0"); return f, s, SeedContext(f, s, 0)

def test_tier1_matches_ac():
    f = Feeder("kerber1", "W3"); rng = np.random.default_rng(1)
    ph = f.design_p_kw * rng.uniform(0, 1.5, (25, f.n_homes)); qh = ph * 0.2
    a = f.tier1(*f.bus_loads(ph, qh)); b = f.tier2(ph, qh)
    assert np.max(np.abs(a["vmin"] - b["vmin"])) < 0.005
    assert np.max(np.abs(a["line_load"] - b["line_load"])) < 2.0
    assert np.max(np.abs(a["trafo_load"] - b["trafo_load"])) < 2.0

def _outside(sd):
    t = np.arange(HOURS)[None, None, :]
    return (t < sd.arr[..., None]) | (t >= sd.dep[..., None])

def test_energy_delivered_and_window(ctx):
    f, s, c = ctx; sd, P = c.sd, c.P
    E = st.feasible_energy(sd, P)
    for plan in (st.s0(sd, P), st.s1(sd, P, c.w0), st.s2(sd, P, c.w0)):
        assert (plan <= P + 1e-9).all()
        assert (plan * _outside(sd)).max() < 1e-9            # nothing outside the plug-in window
        assert (plan.sum(axis=2) <= E + 1e-6).all()
        assert np.mean(np.isclose(plan.sum(axis=2), E, atol=1e-6)) > 0.99   # energy delivered (deadline-aware start)

def test_greedy_energy(ctx):
    f, s, c = ctx; sd = c.sd
    pl = st.greedy_fill(sd, c.P, np.ones(f.n_homes, bool), c.base_total)
    assert np.allclose(pl.sum(axis=2), st.feasible_energy(sd, c.P), atol=1e-6)

def test_attack_identities(ctx):
    f, s, c = ctx
    base = c.evaluate(f, "S1", None, 0)[0]
    for a in ("A1", "A2", "A3", "A4"):
        assert np.array_equal(c.evaluate(f, "S1", a, 0.0)[0], base)
    assert np.array_equal(c.evaluate(f, "S1", "A4", 1.0)[0], c.evaluate(f, "S0", None, 0)[0])

def test_delay_respects_deadline(ctx):
    f, s, c = ctx; sd, P = c.sd, c.P
    base = st.s1(sd, P, c.w0); pl = st.delay(base, sd.dep, P, 3)
    assert (pl * _outside(sd)).max() < 1e-9
    assert np.allclose(pl.sum(axis=2), base.sum(axis=2), atol=1e-6)    # delayed, not lost

def test_nested_monotone_in_expectation(ctx):
    f, s, c = ctx
    v = c.evaluate(f, "S0", None, 0)[0].mean(0)
    assert v[-1] >= v[0]

def test_hc_function():
    frac = np.linspace(0, 1, 6); prob = np.array([0, 0, .02, .08, .2, .5])
    step, interp = hc_from_prob(prob, frac, 0.05)
    assert step == pytest.approx(0.4) and 0.4 < interp < 0.6
    assert hc_from_prob(np.array([.2, .3]), np.array([0, 1.]), .05) == (0.0, 0.0)

def test_weaker_not_better():
    s = Settings(n_days=60, seeds=(0,)); c = SeedContext(Feeder("kerber1", "W0"), s, 0)
    hcs = [hc_from_prob(c.evaluate(Feeder("kerber1", w), "S0", None, 0)[0].mean(0), c.frac, 0.05)[1] for w in ("W0", "W2", "W4")]
    assert hcs[0] >= hcs[1] >= hcs[2]
