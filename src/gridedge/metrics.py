import numpy as np


def rankdata(a):
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    return avg[inv]


def auc(scores, labels):
    """ROC AUC (Mann-Whitney, ties averaged). labels: bool, True = thief."""
    labels = np.asarray(labels, bool); s = np.asarray(scores, float)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[labels].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def threshold_at_fpr(honest_scores, fpr=0.01):
    """Smallest threshold t such that the share of honest scores strictly above t is <= fpr."""
    h = np.sort(np.asarray(honest_scores, float))
    k = int(np.floor(fpr * len(h)))              # honest samples allowed above t
    return h[-k - 1] if k < len(h) else h[0]


def tpr_at_fpr(scores, labels, fpr=0.01, thr=None):
    labels = np.asarray(labels, bool); s = np.asarray(scores, float)
    if thr is None:
        thr = threshold_at_fpr(s[~labels], fpr)
    return float((s[labels] > thr).mean()), float((s[~labels] > thr).mean()), thr


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def ci95(x):
    """Mean and half-width of a 95 % interval (t, n-1 dof; table for the seed counts used here, else 1.96)."""
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return float(x.mean()), float("nan")
    t = {19: 2.093, 9: 2.262, 4: 2.776, 29: 2.045}.get(n - 1, 1.96)
    return float(x.mean()), float(t * x.std(ddof=1) / np.sqrt(n))
