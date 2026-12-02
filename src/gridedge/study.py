"""Shared experiment plumbing: seed sets, dataset construction, calibrated thresholds.
Seed sets are disjoint: TEST 0-19, CAL 2000-2029 (thresholds only), TRAIN 1000-1039 (supervised models only)."""
from __future__ import annotations
import numpy as np
from .gen import FeederConfig, make_feeder, inject_thieves
from .detect import zscore_scores, features, feeder_balance
from .theft import MAIN_TYPES
from .metrics import threshold_at_fpr

BASE = dict(loss_frac=0.05, loss_unc=0.2, head_sigma=0.005, cust_sigma=0.01)
TEST_SEEDS = list(range(20))
TRAIN_SEEDS = list(range(1000, 1040))
CAL_SEEDS = list(range(2000, 2030))
CLEAN_CAL_SEEDS = list(range(3000, 3200))
N_THIEVES = 6                       # of 60 customers = 10 % prevalence in E1


def feeder(seed, **kw):
    return make_feeder(FeederConfig(seed=seed, **{**BASE, **kw}))


def meter_table(g):
    """All per-meter detector outputs for an (injected) feeder."""
    zs, zp = zscore_scores(g.R, mode="frozen")
    _, zpr = zscore_scores(g.R, mode="rolling")
    return dict(z_self=zs, z_peer=zp, z_peer_roll=zpr, X=features(g.R), y=g.thief.copy(), type=g.theft_type.copy())


def train_set(types=MAIN_TYPES, **kw):
    """Training feeders: thief count cycles through 3, 6, 9; types drawn from `types` (the four main mechanisms)."""
    Xs, ys = [], []
    for i, s in enumerate(TRAIN_SEEDS):
        g = inject_thieves(feeder(s, **kw), (3, 6, 9)[i % 3], list(types), seed=s)
        t = meter_table(g); Xs.append(t["X"]); ys.append(t["y"])
    return np.concatenate(Xs), np.concatenate(ys)


def cal_tables(n_thieves=N_THIEVES, **kw):
    """Feeders with the same prevalence and the four mechanisms mixed; only the HONEST meters' scores are used for thresholds."""
    return [meter_table(inject_thieves(feeder(s, **kw), n_thieves, list(MAIN_TYPES), seed=s)) for s in CAL_SEEDS]


def clean_residuals(n=len(CLEAN_CAL_SEEDS), **kw):
    return np.array([feeder_balance(feeder(s, **kw))[0] for s in CLEAN_CAL_SEEDS[:n]])


def honest_threshold(tables, key, fpr=0.01):
    h = np.concatenate([t[key][~t["y"]] for t in tables])
    return threshold_at_fpr(h, fpr)


# ------------------------------------------------------------------ supervised models
from . import nn


def fit_models(seed=0, epochs=500, **kw):
    """Train LR (8-1) and MLP (8-8-1) on the TRAIN seeds only. Standardisation statistics come from the training set."""
    X, y = train_set(**kw)
    mu, sd = nn.standardise_fit(X); Xs = nn.prep(X, mu, sd)
    lr = nn.train(Xs, y, [8, 1], seed, epochs=epochs)
    mlp = nn.train(Xs, y, [8, 8, 1], seed, epochs=epochs)
    return dict(mu=mu, sd=sd, lr=lr, mlp=mlp, Xs=Xs, y=y)


def model_scores(m, X, which="mlp", w_bits=8, act_bits=8):
    Xs = nn.prep(X, m["mu"], m["sd"])
    if which in ("lr", "mlp"):
        return nn.forward(m[which], Xs)
    base = "lr" if which.startswith("lr") else "mlp"
    q = nn.quantise_model(m[base], m["Xs"], w_bits, act_bits)
    return nn.int_scores(q, Xs)
