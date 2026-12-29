"""Central parameters. Every number that is an assumption lives here, with its source."""
from dataclasses import dataclass, field, asdict
import hashlib, json
from typing import Optional

HOURS = 24            # one simulated day = 24 hourly steps starting at 12:00 (noon)
WINDOW_START_CLOCK = 12

def clock_to_t(clock_hour):
    """Clock hour (0-24) -> index in the noon-to-noon simulation window."""
    return (clock_hour - WINDOW_START_CLOCK) % 24

@dataclass(frozen=True)
class Weakness:
    name: str
    k_z: float      # line impedance multiplier
    k_s: float      # transformer rating multiplier

# Weakness ladder. W0-W4 were set when the base load was 3.2 kW/home; at the decided ADMD of
# 0.30 kW they no longer bind (W0-W3 host full penetration, W4 hosts 81-89 %), so W5 and W6 were
# added on 22 Dec 2026. The anchor is the ECG technical information page: about 159 kVA of
# distribution transformer serving about 159 customers, i.e. roughly 1 kVA per customer. Every
# Kerber feeder is far better provisioned than that, which is what the k_s sweep represents.
# Resulting transformer capacity per home (kVA):
#   kerber_village (400 kVA / 57 homes): W0 7.02, W4 3.51, W5 2.46, W6 1.76
#   kerber1        (160 kVA / 13 homes): W0 12.31, W4 6.15, W5 4.31, W6 3.08
# E0 must pass at W5 and W6 before any result from them is quoted: Tier 1 is a linearisation and
# its error grows with impedance, and k_z = 5.0 is well beyond anything previously validated.
WEAKNESS = {w.name: w for w in [
    Weakness("W0", 1.0, 1.0), Weakness("W1", 1.5, 1.0), Weakness("W2", 2.0, 0.8),
    Weakness("W3", 2.5, 0.65), Weakness("W4", 3.0, 0.5),
    Weakness("W5", 4.0, 0.35), Weakness("W6", 5.0, 0.25)]}

@dataclass(frozen=True)
class Limits:
    v_min: float = 0.90      # ECG +/-10 % of 230/400 V (Methodology 3.2)
    v_max: float = 1.10
    line_max: float = 100.0  # percent of rated current
    trafo_max: float = 100.0 # percent of rated apparent power

@dataclass(frozen=True)
class EVModel:
    arrival_means: tuple = (18.5, 21.0)   # clock hours, truncated Gaussian mixture (assumption, Methodology 3.5)
    arrival_sds: tuple = (1.2, 1.0)
    arrival_weights: tuple = (0.65, 0.35)
    arrival_lo: float = 16.0
    arrival_hi: float = 24.0
    arrival_shift: float = 0.0            # sensitivity: +/-1.5 h
    arrival_spread: float = 1.0           # sensitivity: 0.5, 1.5
    energy_scale: float = 1.0             # sensitivity: 0.75, 1.25
    dwell_mode: str = "dataset"           # "dataset" (Utrecht/ACN sessions) or "overnight" (depart 06-08 h)
    depart_cap_clock: float = 8.0         # sessions end by 08:00 (Methodology 3.5)

@dataclass(frozen=True)
class BaseLoad:
    # After-diversity maximum demand (ADMD) per home on a MEDIAN ECG day, in kW.
    #
    # DECIDED 22 Dec 2026: 0.30 kW. Rationale in
    # 02_Documents/14-household-demand-validation-2026-12-22.md:
    #   * This model applies a FEEDER-level ECG shape to every home, so the parameter it needs
    #     is an after-diversity figure, not an individual household peak.
    #   * Diawuo, Sakah, de la Rue du Can, Baptista & Silva (2020), Sustainable Cities and
    #     Society 59:102235, Table 6, measured diversified household peak demand (DHPD) for
    #     80 Ghanaian households; the 13 appliances sum to 0.559 kW, an upper bound because it
    #     assumes every appliance peaks in the same hour.
    #   * The same paper's national figures give residential peak per electrified household of
    #     roughly 0.14 to 0.17 kW.
    #   * Plausible band 0.15 to 0.56 kW; 0.30 is the central estimate.
    #   * The earlier 1.0 kW was an INDIVIDUAL peak (Sakah et al. 2019: 3,234 kWh/yr = 0.37 kW
    #     mean, / load factor 0.37). Correct as such, but the wrong quantity here.
    # Caveat to state in the paper: small feeders are less diverse than national aggregates, so
    # a 13- or 57-home feeder sits above the national ADMD. Sweep 0.15 to 0.56 in E3.
    #
    # The ECG day library is normalised so the MEDIAN day-peak is 1.0, so this value is the
    # per-home demand at that median day-peak; individual days scale above and below it.
    kw_per_home: float = 0.30
    # Legacy parameterisation: multiplier on the benchmark feeder's own design load per home.
    # Used only when kw_per_home is None. Retained so earlier runs can be reproduced, but it
    # is NOT comparable across feeders: Kerber design loads are 8 kW/home (landnetz 1 and 2),
    # 6 kW/home (dorfnetz) and 2 kW/home (vorstadtnetz), so one multiplier means a different
    # absolute load on each feeder. Absolute kW is what makes the second feeder comparable.
    level: Optional[float] = None
    sigma_hour: float = 0.20     # household hourly noise (lognormal), added because ECG data are feeder-level
    sigma_home_day: float = 0.20 # household-day scale noise
    daytype: str = "all"         # "all", "weekday", "weekend"

@dataclass(frozen=True)
class Tariff:
    cheap_start_clock: float = 22.0
    cheap_end_clock: float = 6.0

@dataclass(frozen=True)
class Settings:
    # Headline feeder, decided 22 Dec 2026: kerber_village (dorfnetz, 57 homes). Chosen over
    # kerber1 (13 homes) because this study's mechanism is load diversity and 13 homes is too
    # few for it, and over kerber_suburban (146 homes) because the penetration grid caps at 21
    # levels either way while suburban costs about five times more to run. kerber1 is now the
    # second feeder.
    feeder: str = "kerber_village"
    charger_kw: float = 7.4
    bg_voltage: float = 1.00     # upstream voltage factor (1.00, 0.97, 0.95)
    n_days: int = 500
    seeds: tuple = tuple(range(10))
    alpha: tuple = (0.01, 0.05, 0.10)
    limits: Limits = field(default_factory=Limits)
    ev: EVModel = field(default_factory=EVModel)
    base: BaseLoad = field(default_factory=BaseLoad)
    tariff: Tariff = field(default_factory=Tariff)
    delay_hours: int = 2         # attack A2 base case
    tier: int = 1                # 1 = fast model, 2 = pandapower AC

    def hash(self):
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:10]
