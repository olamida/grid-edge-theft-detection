"""Localisation with a feeder-head balance meter: how many inspections (site visits) and meter-reads (remote sub-feeder balance
tests) are needed to find the thieves? (i) random inspection, (ii) ranking by detector score, (iii) adaptive bisection over
sub-feeders that each have a balance meter (group-testing style). A simulation of a textbook idea, not a novel method."""
from __future__ import annotations
import numpy as np
from .gen import SPD
from .detect import balance_residual, balance_tolerance, BASE_DAYS


def group_positive(f, group, rng, assume=None, start_day=BASE_DAYS, z=2.0):
    """One sub-feeder balance test for the customers in `group`: the sub-meter sees their TRUE load plus loss k(1+u)L^2 and a
    gain error (fresh draw per meter); the test compares the implied customer energy with the sum of REPORTED readings."""
    c = f.cfg; sl = slice(start_day * SPD, None)
    load = f.C[group][:, sl].sum(0)
    u = rng.uniform(-c.loss_unc, c.loss_unc) if c.loss_unc > 0 else 0.0
    g = rng.normal(0, c.head_sigma) if c.head_sigma > 0 else 0.0
    head = (load + f.k_nom * (1 + u) * load ** 2) * (1 + g)
    res, L = balance_residual(head, f.R[group][:, sl].sum(0), f.k_nom)
    lu, hs, cs = assume if assume is not None else (c.loss_unc, c.head_sigma, c.cust_sigma)
    return res > balance_tolerance(L, f.k_nom, lu, hs, cs, len(group), z), 1


def bisect_search(f, rng, assume=None):
    """Adaptive bisection. Returns dict(reads, inspections, found, flagged). A positive group of size 1 is inspected."""
    reads = 0; flagged = []
    stack = [np.arange(f.cfg.n_customers)]
    while stack:
        grp = stack.pop()
        pos, n = group_positive(f, grp, rng, assume); reads += n
        if not pos:
            continue
        if len(grp) == 1:
            flagged.append(int(grp[0])); continue
        h = len(grp) // 2
        stack += [grp[h:], grp[:h]]
    flagged = np.array(flagged, int)
    found = int(f.thief[flagged].sum()) if len(flagged) else 0
    return dict(reads=reads, inspections=len(flagged), found=found, flagged=flagged)


def inspections_to_find(order, thief):
    """Inspect customers in `order`; number of inspections until all thieves are found (inf if none exist)."""
    pos = np.nonzero(thief[order])[0]
    return int(pos.max()) + 1 if len(pos) else 0


def recall_within(order, thief, budget):
    k = thief.sum()
    return float(thief[order[:budget]].sum() / k) if k else float("nan")


def random_order(n, rng):
    return rng.permutation(n)


def score_order(score, rng):
    """Descending score, ties broken at random."""
    return np.lexsort((rng.random(len(score)), -np.asarray(score, float)))
