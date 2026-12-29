"""Week-one timing test: how long do Tier 1 and Tier 2 take on THIS machine? Run before the big experiments."""
import time, numpy as np
from evhc.config import Settings
from evhc.network import Feeder
from evhc.sim import SeedContext
f = Feeder("kerber1", "W2"); rng = np.random.default_rng(0)
ph = f.design_p_kw * rng.uniform(0.2, 1.5, (200, f.n_homes)); qh = ph * 0.1
t = time.time(); f.tier2(ph, qh); t2 = (time.time() - t) / 200
t = time.time(); f.tier1(*f.bus_loads(np.tile(ph, (100, 1)), np.tile(qh, (100, 1)))); t1 = (time.time() - t) / 20000
print(f"Tier 2 (pandapower AC): {t2*1000:.1f} ms per snapshot")
print(f"Tier 1 (fast model):    {t1*1e6:.1f} microseconds per snapshot  ({t2/t1:,.0f}x faster)")
s = Settings(n_days=500, seeds=(0,)); ctx = SeedContext(f, s, 0)
t = time.time(); ctx.evaluate(f, "S1", "A3", 1.0); dt = time.time() - t
print(f"One configuration, one seed, 500 days, all penetration levels: {dt:.2f} s")
n_conf = 530 * 3
print(f"Estimated full E4 grid (530 configs x 10 seeds, one charger power): about {dt*530*10/60:.0f} min on one core")
