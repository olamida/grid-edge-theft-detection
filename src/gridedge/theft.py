"""Generic theft / tampering models, labelled by mechanism. Each takes the TRUE per-interval consumption c (T,),
an rng and the start interval, and returns what the meter REPORTS. Nothing before start_t is changed."""
from __future__ import annotations
import numpy as np
from .gen import SPD


def constant_fraction(c, rng, start_t):
    """Under-reports a constant fraction f of consumption (f ~ U(0.3, 0.7))."""
    r = c.copy(); f = rng.uniform(0.3, 0.7)
    r[start_t:] = c[start_t:] * (1 - f)
    return r


def hours_zero(c, rng, start_t):
    """Reports zero during a fixed daily window: night (22:00-06:00) or evening peak (17:00-23:00), chosen per thief."""
    a, b = [(22, 6), (17, 23)][int(rng.integers(2))]
    h = (np.arange(len(c)) % SPD) / 2.0
    m = ((h >= a) | (h < b)) if a > b else ((h >= a) & (h < b))
    m &= np.arange(len(c)) >= start_t
    r = c.copy(); r[m] = 0.0
    return r


def intermittent(c, rng, start_t):
    """Bypass on random days (each day on with probability 0.5): on those days reports (1 - f) of consumption, f ~ U(0.6, 1.0)."""
    D = len(c) // SPD
    on = rng.random(D) < 0.5; f = rng.uniform(0.6, 1.0)
    t = np.arange(len(c))
    m = on[t // SPD] & (t >= start_t)
    r = c.copy(); r[m] = c[m] * (1 - f)
    return r


def _flatten(c, rng, start_t, scale):
    D = len(c) // SPD
    cd = c.reshape(D, SPD); mu = cd.mean(1, keepdims=True)
    r = (scale * (mu + 0.3 * (cd - mu))).reshape(-1)       # mean-reverting profile: 30 % of the intra-day deviation survives
    out = c.copy(); out[start_t:] = r[start_t:]
    return out


def flatten(c, rng, start_t):
    """Reports a flattened (mean-reverting within each day) profile scaled by s ~ U(0.5, 0.8): lower energy and lower variance."""
    return _flatten(c, rng, start_t, rng.uniform(0.5, 0.8))


def flatten_energy_preserved(c, rng, start_t):
    """Stress case, NOT one of the four main mechanisms: flattened profile with the daily energy exactly preserved."""
    return _flatten(c, rng, start_t, 1.0)


def constant_fraction_mild(c, rng, start_t):
    """Stress case, NOT one of the four main mechanisms: constant under-reporting of only 5-15 % of consumption."""
    r = c.copy(); f = rng.uniform(0.05, 0.15)
    r[start_t:] = c[start_t:] * (1 - f)
    return r


THEFT_FUNCS = {"constant_fraction": constant_fraction, "hours_zero": hours_zero,
               "intermittent": intermittent, "flatten": flatten,
               "flatten_energy_preserved": flatten_energy_preserved,
               "constant_fraction_mild": constant_fraction_mild}
MAIN_TYPES = ("constant_fraction", "hours_zero", "intermittent", "flatten")
STRESS_TYPES = ("flatten_energy_preserved", "constant_fraction_mild")
ALL_TYPES = MAIN_TYPES + STRESS_TYPES
