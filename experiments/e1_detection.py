"""E1: detection by theft type. AUC and detection rate at a fixed 1 % false-alarm rate per detector.
Thresholds come from disjoint calibration feeders (never from the test meters); the realised false-alarm rate on test is reported."""
import csv, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/../src")
from gridedge.gen import inject_thieves
from gridedge.detect import feeder_balance
from gridedge.metrics import auc, ci95
from gridedge.study import *
from gridedge.theft import ALL_TYPES

DET = ("z_self", "z_peer", "z_peer_roll", "lr_float", "mlp_float", "mlp_int8")
m = fit_models()
cal = cal_tables()
for t in cal:
    t["lr_float"] = model_scores(m, t["X"], "lr"); t["mlp_float"] = model_scores(m, t["X"], "mlp"); t["mlp_int8"] = model_scores(m, t["X"], "mlp_int8")
thr = {d: honest_threshold(cal, d) for d in DET}
clean = clean_residuals(); thr_bal = float(np.sort(clean)[-int(np.floor(0.01 * len(clean))) - 1])
rows = []
for ty in ALL_TYPES:
    per = {d: dict(auc=[], tpr=[], fpr=[]) for d in DET + ("balance", "balance_tau_rule")}
    for s in TEST_SEEDS:
        g = inject_thieves(feeder(s), N_THIEVES, ty, seed=s)
        t = meter_table(g)
        t["lr_float"] = model_scores(m, t["X"], "lr"); t["mlp_float"] = model_scores(m, t["X"], "mlp"); t["mlp_int8"] = model_scores(m, t["X"], "mlp_int8")
        for d in DET:
            sc = t[d]; per[d]["auc"].append(auc(sc, t["y"]))
            per[d]["tpr"].append(float((sc[t["y"]] > thr[d]).mean())); per[d]["fpr"].append(float((sc[~t["y"]] > thr[d]).mean()))
        res, tau = feeder_balance(g)                     # feeder-level: is this feeder flagged at all?
        per["balance"]["auc"].append(float((res > clean).mean() + 0.5 * (res == clean).mean()))
        per["balance"]["tpr"].append(float(res > thr_bal)); per["balance"]["fpr"].append(float("nan"))
        per["balance_tau_rule"]["auc"].append(float("nan")); per["balance_tau_rule"]["tpr"].append(float(res > tau)); per["balance_tau_rule"]["fpr"].append(float("nan"))
    for d, v in per.items():
        a, ah = ci95([x for x in v["auc"]]) if not np.isnan(v["auc"]).any() else (float("nan"), float("nan"))
        tp, th = ci95(v["tpr"]); fp = float(np.nanmean(v["fpr"])) if not np.isnan(v["fpr"]).all() else float("nan")
        rows.append(dict(theft_type=ty, detector=d, level="feeder" if d.startswith("balance") else "meter", auc=round(a, 4), auc_ci95=round(ah, 4),
                         detect_rate=round(tp, 4), detect_rate_ci95=round(th, 4), realised_fpr=round(fp, 4), n_seeds=len(TEST_SEEDS)))
# clean-feeder false alarm rate of the tau rule on the calibration clean feeders
fa = float(np.mean([feeder_balance(feeder(s))[0] > feeder_balance(feeder(s))[1] for s in CLEAN_CAL_SEEDS[:100]]))
rows.append(dict(theft_type="none", detector="balance_tau_rule", level="feeder", auc="", auc_ci95="", detect_rate=round(fa, 4), detect_rate_ci95="", realised_fpr=round(fa, 4), n_seeds=100))
os.makedirs(f"{H}/../results", exist_ok=True)
with open(f"{H}/../results/e1_detection.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"balance threshold at 1 % clean-feeder FPR: {thr_bal:.4f}; tau-rule false-alarm rate on clean feeders: {fa:.3f}")
for r in rows: print(r["theft_type"], r["detector"], r["auc"], r["detect_rate"], r["realised_fpr"])
