"""E3: localisation effort vs theft prevalence and technical-loss uncertainty, N = 64 customers, four main theft mechanisms mixed.
Random inspection, ranking by detector score (MLP float, and z_peer), adaptive bisection with sub-feeder balance meters.
Inspections = site visits; reads = remote sub-feeder balance tests (bisection only). 20 seeds."""
import csv, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/../src")
from gridedge.gen import inject_thieves
from gridedge.metrics import ci95
from gridedge.localise import *
from gridedge.study import *
from gridedge.theft import MAIN_TYPES

N = 64; SEEDS = list(range(20)); m = fit_models()
rows = []
for lu, ms in ((0.0, 0), (0.0, 1), (0.2, 1), (0.5, 1)):      # ms=0: noise-free meters (head and customer gain error 0); ms=1: baseline errors
    kw = dict(head_sigma=0.0, cust_sigma=0.0) if ms == 0 else {}
    for k in (1, 3, 6, 12, 24):
        acc = {key: [] for key in ("rand", "mlp", "zpeer", "gt_insp", "gt_reads", "gt_rec", "gt_fp", "rand_at", "mlp_at", "zpeer_at")}
        for s in SEEDS:
            g = inject_thieves(feeder(s, n_customers=N, loss_unc=lu, **kw), k, list(MAIN_TYPES), seed=s)
            rng = np.random.default_rng([s, k, 5])
            t = meter_table(g); sc = {"mlp": model_scores(m, t["X"], "mlp"), "zpeer": t["z_peer"]}
            ro = random_order(N, rng); acc["rand"].append(inspections_to_find(ro, g.thief))
            for key in ("mlp", "zpeer"):
                acc[key].append(inspections_to_find(score_order(sc[key], rng), g.thief))
            r = bisect_search(g, rng)
            acc["gt_insp"].append(r["inspections"]); acc["gt_reads"].append(r["reads"]); acc["gt_rec"].append(r["found"] / k)
            acc["gt_fp"].append(r["inspections"] - r["found"])
            b = max(r["inspections"], 1)             # same site-visit budget as bisection used
            acc["rand_at"].append(recall_within(ro, g.thief, b))
            acc["mlp_at"].append(recall_within(score_order(sc["mlp"], rng), g.thief, b)); acc["zpeer_at"].append(recall_within(score_order(sc["zpeer"], rng), g.thief, b))
        row = dict(loss_unc=lu, meter_error="none" if ms == 0 else "baseline", n_customers=N, n_thieves=k, prevalence=round(k / N, 4), n_seeds=len(SEEDS))
        for key, v in acc.items():
            mu, h = ci95(v); row[key] = round(mu, 3); row[key + "_ci95"] = round(h, 3)
        rows.append(row)
with open(f"{H}/../results/e3_localisation.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: r[k] for k in ("loss_unc", "meter_error", "n_thieves", "rand", "mlp", "zpeer", "gt_insp", "gt_reads", "gt_rec", "gt_fp", "rand_at", "mlp_at")})
