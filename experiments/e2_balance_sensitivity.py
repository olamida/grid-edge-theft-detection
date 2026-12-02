"""E2: when does the feeder energy-balance test stop working? Sweep the TRUE technical-loss uncertainty and meter error.
'matched': the tolerance uses the true error budget. 'fixed': the tolerance keeps the baseline assumptions (0.2, 0.005, 0.01)
while the truth degrades. Thieves: constant_fraction, 3 or 6 of 60 customers."""
import csv, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/../src")
from gridedge.gen import inject_thieves, SPD
from gridedge.detect import feeder_balance, BASE_DAYS
from gridedge.metrics import ci95
from gridedge.study import feeder, BASE

SEEDS = list(range(20)); FIXED = (BASE["loss_unc"], BASE["head_sigma"], BASE["cust_sigma"])
rows = []
for lu in (0.0, 0.1, 0.2, 0.5, 1.0):
    for sm in (0.0, 0.005, 0.01, 0.02, 0.05):
        for mode in ("matched", "fixed"):
            fp, t3, t6, sh3, sh6, tau = [], [], [], [], [], []
            for s in SEEDS:
                f = feeder(s, loss_unc=lu, head_sigma=sm, cust_sigma=sm)
                ass = None if mode == "matched" else FIXED
                r0, ta = feeder_balance(f, assume=ass); fp.append(float(r0 > ta)); tau.append(ta)
                for k, tl, sl in ((3, t3, sh3), (6, t6, sh6)):
                    g = inject_thieves(f, k, "constant_fraction", seed=s)
                    r, ta = feeder_balance(g, assume=ass); tl.append(float(r > ta))
                    e = slice(BASE_DAYS * SPD, None); sl.append(float(((g.C * g.gain[:, None])[:, e].sum() - g.R[:, e].sum()) / g.C[:, e].sum()))
            rows.append(dict(true_loss_unc=lu, meter_sigma=sm, tolerance_mode=mode, false_alarm_rate=round(np.mean(fp), 3),
                             detect_k3=round(np.mean(t3), 3), detect_k3_ci95=round(ci95(t3)[1], 3), detect_k6=round(np.mean(t6), 3), detect_k6_ci95=round(ci95(t6)[1], 3),
                             mean_tolerance=round(float(np.mean(tau)), 4), stolen_share_k3=round(float(np.mean(sh3)), 4), stolen_share_k6=round(float(np.mean(sh6)), 4), n_seeds=len(SEEDS)))
with open(f"{H}/../results/e2_balance_sensitivity.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    if r["true_loss_unc"] in (0.0, 0.5, 1.0) and r["meter_sigma"] in (0.0, 0.02, 0.05): print(r)
