"""Detectors: (a) feeder energy balance with technical-loss tolerance, (b) per-meter z-scores vs own history and vs peers,
and the engineered features for the supervised detector (nn.py)."""
from __future__ import annotations
import numpy as np
from .gen import SPD, invert_head

FEATURE_NAMES = ("energy_vs_peers", "night_share_change", "evening_share_change", "halfhour_cv_ratio",
                 "daily_cv_ratio", "zero_share_change", "longest_zero_run", "low_day_share")
BASE_DAYS = 14


# ---------------------------------------------------------------- (a) energy balance
def balance_residual(head, R_sum_series, k_nom):
    """Fraction of estimated customer energy that the customer meters do not account for.
    head: head-meter series; R_sum_series: summed reported series over the same intervals."""
    L = invert_head(head, k_nom)
    return float((L.sum() - R_sum_series.sum()) / L.sum()), L


def balance_tolerance(L_est, k_nom, loss_unc, head_sigma, cust_sigma, n_cust, z=2.0):
    """Tolerance on the residual fraction: nominal technical-loss share x its uncertainty + z x meter-gain error."""
    loss_share = k_nom * float((L_est ** 2).sum()) / float(L_est.sum())
    return loss_share * loss_unc + z * np.sqrt(head_sigma ** 2 + cust_sigma ** 2 / n_cust) + 1e-6


def feeder_balance(f, start_day=BASE_DAYS, assume=None):
    """(residual fraction, tolerance). `assume` = (loss_unc, head_sigma, cust_sigma) the utility ASSUMES; default: the true values."""
    sl = slice(start_day * SPD, None)
    res, L = balance_residual(f.head[sl], f.R[:, sl].sum(0), f.k_nom)
    c = f.cfg
    lu, hs, cs = assume if assume is not None else (c.loss_unc, c.head_sigma, c.cust_sigma)
    tau = balance_tolerance(L, f.k_nom, lu, hs, cs, c.n_customers)
    return res, float(tau)


# ---------------------------------------------------------------- (b) z-scores
def _weekend(D):
    return (np.arange(D) % 7) >= 5


def _window_stats(logE, d0, d1, target_weekend):
    """Expected log-energy for a target day type and residual std (self and peer-relative) from days [d0, d1)."""
    we = _weekend(logE.shape[1])[d0:d1]
    W = logE[:, d0:d1]
    mu = {k: W[:, we == k].mean(1) for k in (False, True)}
    resid = W - np.where(we[None, :], mu[True][:, None], mu[False][:, None])
    dof = max(W.shape[1] - 2, 1)
    s_self = np.sqrt((resid ** 2).sum(1) / dof) + 1e-3
    u = resid - np.median(resid, axis=0, keepdims=True)
    s_peer = np.sqrt((u ** 2).sum(1) / dof) + 1e-3
    return mu[bool(target_weekend)], s_self, s_peer


def zscore_scores(R, base=BASE_DAYS, mode="frozen", window=14):
    """Per-meter suspicion scores (higher = more suspicious, i.e. energy below expectation).
    self: z of the day's log-energy against the meter's own history (same day type).
    peer: the same after subtracting the across-meter median residual of that day (removes weather/common mode).
    frozen: baseline = days [0, base); rolling: baseline = the `window` days before each day.
    Score = minus the mean daily z over days base..D-1."""
    N, T = R.shape; D = T // SPD
    E = R.reshape(N, D, SPD).sum(2)
    logE = np.log(E + 0.05)
    we = _weekend(D)
    zs, zp = [], []
    cache = {}
    for d in range(base, D):
        d0, d1 = (0, base) if mode == "frozen" else (d - window, d)
        key = (d0, d1, bool(we[d]))
        if key not in cache:
            cache[key] = _window_stats(logE, d0, d1, we[d])
        mu, ss, sp = cache[key]
        r = logE[:, d] - mu
        zs.append(r / ss)
        zp.append((r - np.median(r)) / sp)
    return -np.mean(zs, axis=0), -np.mean(zp, axis=0)


# ---------------------------------------------------------------- supervised features
def _zero_run(z):
    cur = np.zeros(z.shape[0]); best = np.zeros(z.shape[0])
    for t in range(z.shape[1]):
        cur = (cur + 1) * z[:, t]
        best = np.maximum(best, cur)
    return best


def features(R, base=BASE_DAYS):
    """Eight engineered features per meter comparing the evaluation period (days base..) with the first `base` days.
    Peer-relative features subtract the across-meter median (the data concentrator would broadcast one value per day)."""
    N, T = R.shape; D = T // SPD
    X = R.reshape(N, D, SPD)
    b, e = X[:, :base], X[:, base:]
    we = _weekend(D); wb, wev = we[:base], we[base:]
    med = lambda v: v - np.median(v)
    Eb, Ee = b.sum(2), e.sum(2)
    # 1 energy change vs peers (log ratio of day-type-matched mean energy, minus peer median)
    mu_b = np.where(wev[None, :], Eb[:, wb].mean(1, keepdims=True), Eb[:, ~wb].mean(1, keepdims=True))
    f0 = med(np.log((Ee + 0.05) / (mu_b + 0.05)).mean(1))
    # 2/3 night (00-06) and evening (17-23) share of daily energy, eval vs base
    def share(sl):
        return lambda A: A[:, :, sl].sum((1, 2)) / (A.sum((1, 2)) + 1e-9)
    f1 = med(np.log((share(slice(0, 12))(e) + 0.01) / (share(slice(0, 12))(b) + 0.01)))
    f2 = med(np.log((share(slice(34, 46))(e) + 0.01) / (share(slice(34, 46))(b) + 0.01)))
    # 4 half-hour coefficient of variation ratio; 5 daily-energy CV ratio
    cv = lambda A: A.reshape(N, -1).std(1) / (A.reshape(N, -1).mean(1) + 1e-9)
    f3 = med(np.log((cv(e) + 1e-3) / (cv(b) + 1e-3)))
    dcv = lambda A: A.sum(2).std(1) / (A.sum(2).mean(1) + 1e-9)
    f4 = med(np.log((dcv(e) + 1e-3) / (dcv(b) + 1e-3)))
    # 6 zero-reading share change, 7 longest zero run (days), 8 share of eval days below half the day-type baseline
    zb = (b.reshape(N, -1) == 0).mean(1); ze = (e.reshape(N, -1) == 0)
    f5 = ze.mean(1) - zb
    f6 = _zero_run(ze) / SPD
    f7 = (Ee < 0.5 * mu_b).mean(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)
