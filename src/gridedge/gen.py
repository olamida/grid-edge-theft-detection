"""Synthetic smart-meter feeder generator (30-minute readings, 100 % synthetic).

Customers follow one of four household/business archetypes with a daily and weekly shape, a slow
temperature-like common component, day-to-day and half-hour noise and occasional outages.
A feeder-head meter sees the customers' TRUE consumption plus technical loss k*load^2 per interval
(k uncertain by a configurable fraction) and a gain error.  Customer meters report TRUE consumption
times a per-meter gain error; theft models (theft.py) change only what the meter REPORTS.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

SPD = 48                                   # readings per day (30-minute intervals)
ARCHETYPES = ("commuter", "home_all_day", "night_shift", "small_shop")


@dataclass(frozen=True)
class FeederConfig:
    seed: int = 0
    n_customers: int = 60
    days: int = 42
    loss_frac: float = 0.05      # nominal technical loss as a fraction of load at mean load (k_nom = loss_frac / mean load)
    loss_unc: float = 0.0        # true k = k_nom * (1 + u), u ~ U(-loss_unc, +loss_unc)
    head_sigma: float = 0.0      # feeder-head meter gain error, std (fraction)
    cust_sigma: float = 0.0      # customer meter gain error, std (fraction), one fixed gain per meter
    outage_prob: float = 0.01    # per customer per day
    temp_amp: float = 4.0        # amplitude of the slow temperature-like component (arbitrary units)


@dataclass
class Feeder:
    cfg: FeederConfig
    C: np.ndarray            # (N, T) true consumption, kWh per interval
    R: np.ndarray            # (N, T) reported by customer meters, kWh per interval
    head: np.ndarray         # (T,) feeder-head meter reading, kWh per interval
    load: np.ndarray         # (T,) sum of true consumption
    loss: np.ndarray         # (T,) true technical loss
    k_nom: float
    gain: np.ndarray         # (N,) customer meter gains
    arche: np.ndarray        # (N,) archetype index
    thief: np.ndarray        # (N,) bool
    theft_type: np.ndarray   # (N,) str, '' for honest
    start_day: int = -1


def _bump(h, mu, sd):
    d = (h - mu + 12.0) % 24.0 - 12.0
    return np.exp(-0.5 * (d / sd) ** 2)


def week_profile(name: str) -> np.ndarray:
    """(2, 48): weekday / weekend shape, normalised to mean 1 over the week."""
    h = np.arange(SPD) / 2.0
    if name == "commuter":
        wd = 0.25 + 0.9 * _bump(h, 7, 1.0) + 1.3 * _bump(h, 19.5, 2.0)
        we = 0.30 + 0.7 * _bump(h, 10, 1.5) + 0.8 * _bump(h, 13, 1.5) + 1.3 * _bump(h, 19.5, 2.0)
    elif name == "home_all_day":
        wd = 0.50 + 0.7 * _bump(h, 12, 3.0) + 0.9 * _bump(h, 19, 2.0)
        we = 0.55 + 0.8 * _bump(h, 12, 3.5) + 0.9 * _bump(h, 19, 2.0)
    elif name == "night_shift":
        wd = 0.30 + 1.0 * _bump(h, 2.5, 2.0) + 0.7 * _bump(h, 17, 1.5) + 0.2 * _bump(h, 12, 2.0)
        we = 0.35 + 0.6 * _bump(h, 2.5, 2.0) + 0.8 * _bump(h, 18, 2.5)
    elif name == "small_shop":
        wd = 0.20 + 1.2 * ((h >= 8.5) & (h < 19)) + 0.3 * _bump(h, 13, 1.0)
        we = 0.20 + 0.5 * ((h >= 9) & (h < 15))
    else:
        raise ValueError(name)
    p = np.stack([wd, we])
    return p / ((5 * p[0].mean() + 2 * p[1].mean()) / 7.0)


def consumption(cfg: FeederConfig):
    """True consumption C (N, T) in kWh per interval and the archetype index per customer."""
    ss = np.random.SeedSequence(cfg.seed)
    r_c, r_t, r_n, r_o = [np.random.default_rng(s) for s in ss.spawn(4)]
    N, D = cfg.n_customers, cfg.days
    T = D * SPD
    arche = r_c.integers(0, len(ARCHETYPES), N)
    scale = 0.45 * r_c.lognormal(0.0, 0.35, N)               # mean power, kW
    beta = r_c.uniform(0.01, 0.03, N)                        # temperature sensitivity
    prof = np.stack([week_profile(a) for a in ARCHETYPES])   # (4, 2, 48)
    t = np.arange(T)
    day, hh = t // SPD, t % SPD
    weekend = ((day % 7) >= 5).astype(int)
    shape = prof[arche[:, None], weekend[None, :], hh[None, :]]
    ar = np.zeros(D)
    for d in range(1, D):
        ar[d] = 0.7 * ar[d - 1] + r_t.normal(0, 1.5)
    temp_d = cfg.temp_amp * np.sin(2 * np.pi * np.arange(D) / 50.0 + r_t.uniform(0, 2 * np.pi)) + ar
    temp = temp_d[day] + 2.0 * np.sin(2 * np.pi * (hh / 2.0 - 9) / 24.0)
    mult = np.clip(1.0 + beta[:, None] * temp[None, :], 0.4, None)
    dayf = r_n.lognormal(0.0, 0.12, (N, D))[:, day]
    gam = r_n.gamma(6.0, 1 / 6.0, (N, T))
    C = scale[:, None] * shape * mult * dayf * gam * 0.5
    ev = r_o.random((N, D)) < cfg.outage_prob
    for i, d in zip(*np.nonzero(ev)):
        s = int(r_o.integers(0, SPD)); n = int(r_o.integers(2, 13))
        C[i, d * SPD + s: min(d * SPD + s + n, T)] = 0.0
    return C, arche


def invert_head(head, k):
    """Customer load L solving L + k L^2 = head (head = load + loss)."""
    if k <= 0:
        return head.copy()
    return (-1.0 + np.sqrt(1.0 + 4.0 * k * np.maximum(head, 0.0))) / (2.0 * k)


def head_meter(load, loss_frac, loss_unc, head_sigma, rng):
    """Feeder-head reading for a given true load series; returns (head, loss_true, k_nom)."""
    k_nom = loss_frac / load.mean()
    u = rng.uniform(-loss_unc, loss_unc) if loss_unc > 0 else 0.0
    loss = k_nom * (1.0 + u) * load ** 2
    g = rng.normal(0.0, head_sigma) if head_sigma > 0 else 0.0
    return (load + loss) * (1.0 + g), loss, k_nom


def make_feeder(cfg: FeederConfig) -> Feeder:
    C, arche = consumption(cfg)
    r_l, r_g = [np.random.default_rng(s) for s in np.random.SeedSequence([cfg.seed, 99]).spawn(2)]
    load = C.sum(0)
    head, loss, k_nom = head_meter(load, cfg.loss_frac, cfg.loss_unc, cfg.head_sigma, r_l)
    gain = 1.0 + (r_g.normal(0, cfg.cust_sigma, cfg.n_customers) if cfg.cust_sigma > 0 else 0.0)
    gain = np.broadcast_to(gain, (cfg.n_customers,)).copy()
    N = cfg.n_customers
    return Feeder(cfg, C, C * gain[:, None], head, load, loss, k_nom, gain, arche,
                  np.zeros(N, bool), np.array([""] * N, dtype=object))


def inject_thieves(f: Feeder, n_thieves: int, types, start_day: int = 14, seed: int = 0) -> Feeder:
    """Return a copy of f in which n_thieves random customers run a theft model from start_day.
    types: a name or a list of names (one drawn per thief). Consumption C and the head meter are unchanged."""
    from .theft import THEFT_FUNCS
    types = [types] if isinstance(types, str) else list(types)
    rng = np.random.default_rng([f.cfg.seed, seed, 777])
    N = f.cfg.n_customers
    idx = rng.choice(N, size=n_thieves, replace=False)
    R = f.C * f.gain[:, None]
    thief = np.zeros(N, bool)
    tt = np.array([""] * N, dtype=object)
    for i in idx:
        ty = types[int(rng.integers(len(types)))]
        R[i] = THEFT_FUNCS[ty](f.C[i], rng, start_day * SPD) * f.gain[i]
        thief[i] = True
        tt[i] = ty
    return replace(f, R=R, thief=thief, theft_type=tt, start_day=start_day)
