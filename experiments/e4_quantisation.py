"""E4: integer bit-width vs accuracy and uplink savings. Weights and activations both at `bits` (symmetric, per-tensor, int accumulators).
Five training seeds for the model; 20 test feeders (4 main mechanisms mixed, 6 thieves) and 20 'mild' constant-fraction feeders (stress).
Thresholds for the 1 % false-alarm rate come from the calibration feeders, separately for each model/bit width."""
import csv, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f"{H}/../src")
from gridedge.gen import inject_thieves
from gridedge.metrics import auc, ci95, threshold_at_fpr
from gridedge.study import *
from gridedge.theft import MAIN_TYPES
from gridedge import nn, edge, cexport

cal = cal_tables()
sets = {"mixed_main": [meter_table(inject_thieves(feeder(s), N_THIEVES, list(MAIN_TYPES), seed=s)) for s in TEST_SEEDS],
        "mild_stress": [meter_table(inject_thieves(feeder(s), N_THIEVES, "constant_fraction_mild", seed=s)) for s in TEST_SEEDS]}
cal_X = np.concatenate([t["X"] for t in cal]); cal_y = np.concatenate([t["y"] for t in cal])
MODEL_SEEDS = [0, 1, 2, 3, 4]; BITS = (None, 8, 6, 5, 4, 3, 2)           # None = float
res = {}; size = {}
for ms in MODEL_SEEDS:
    m = fit_models(seed=ms)
    for arch in ("lr", "mlp"):
        for b in BITS:
            if b is None:
                f = lambda X: model_scores(m, X, arch)
            else:
                f = (lambda b, arch: lambda X: model_scores(m, X, arch + "_int", b, b))(b, arch)
            thr = threshold_at_fpr(f(cal_X)[~cal_y], 0.01)
            for name, ts in sets.items():
                X = np.concatenate([t["X"] for t in ts]); y = np.concatenate([t["y"] for t in ts])
                sc = f(X)
                ref = model_scores(m, X, arch)
                thr_f = threshold_at_fpr(model_scores(m, cal_X, arch)[~cal_y], 0.01)
                res.setdefault((arch, b, name), []).append(dict(auc=auc(sc, y), tpr=float((sc[y] > thr).mean()), fpr=float((sc[~y] > thr).mean()),
                                                               flag_agree=float(((sc > thr) == (ref > thr_f)).mean()), flag_rate=float((sc > thr).mean())))
            if b is not None:
                q = nn.quantise_model(m[arch], m["Xs"], b, b); c = nn.counts(q); size[(arch, b)] = c
            else:
                size[(arch, b)] = None
rows = []
fl_rate = {}
for (arch, b, name), v in res.items():
    ar = lambda k: ci95([r[k] for r in v])
    c = size[(arch, b)]
    if b is None:
        nw = 8 if arch == "lr" else 72; nb = 1 if arch == "lr" else 9
        flash = 4 * (nw + nb); ram = ""; act = 32
    else:
        flash = c["flash_bytes_packed"]; ram = c["ram_bytes"]; act = b
    rows.append(dict(model=arch, bits="float32" if b is None else b, test_set=name, n_model_seeds=len(MODEL_SEEDS),
                     auc=round(ar("auc")[0], 4), auc_ci95=round(ar("auc")[1], 4), tpr_at_cal_1pct=round(ar("tpr")[0], 4), tpr_ci95=round(ar("tpr")[1], 4),
                     realised_fpr=round(ar("fpr")[0], 4), flag_agreement_with_float=round(ar("flag_agree")[0], 4),
                     n_weights=(8 if arch == "lr" else 72), flash_bytes_weights_packed=flash, ram_bytes_inference=ram,
                     uplink_B_per_day_features=edge.uplink_bytes_per_day("daily_features", act_bits=act),
                     flag_rate=round(ar("flag_rate")[0], 4)))
os.makedirs(f"{H}/../results", exist_ok=True)
with open(f"{H}/../results/e4_quantisation.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---- uplink policies (edge cost); flag rate = mean flag rate of the int8 MLP on mixed_main at its calibrated threshold
fr = [r for r in rows if r["model"] == "mlp" and r["bits"] == 8 and r["test_set"] == "mixed_main"][0]["flag_rate"]
up = []
for pol in ("raw_each_reading", "raw_daily_batch", "daily_features", "flags_only"):
    for ov in (edge.OVERHEAD_B, 0):
        up.append(dict(policy=pol, overhead_B=ov, bytes_per_meter_day=round(edge.uplink_bytes_per_day(pol, 8, flag_rate_per_window=fr, overhead=ov), 3)))
for r in up: r["vs_raw_daily_batch"] = round(r["bytes_per_meter_day"] / [u for u in up if u["policy"] == "raw_daily_batch" and u["overhead_B"] == r["overhead_B"]][0]["bytes_per_meter_day"], 4)
with open(f"{H}/../results/e4_uplink.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(up[0])); w.writeheader(); w.writerows(up)

# ---- model memory (counted) + C check (measured only if clang present; no ARM linker/hardware used)
m = fit_models(seed=0); q = nn.quantise_model(m["mlp"], m["Xs"], 8, 8); Xq = nn.quantise_input(q, nn.prep(sets["mixed_main"][0]["X"], m["mu"], m["sd"]))
out_c = cexport.compile_and_run(q, Xq); ref = np.array([nn.int_forward_ref(q, x) for x in Xq])
exact = None if out_c is None else bool((out_c == ref).all())
arm = cexport.object_size_arm(q)
c = nn.counts(q)
mem = [dict(item="mlp_8-8-1_int8_n_weights", value=c["n_weights"]), dict(item="mlp_flash_bytes_int8_storage_counted", value=c["flash_bytes_int8_storage"]),
       dict(item="mlp_ram_bytes_inference_counted", value=c["ram_bytes"]), dict(item="feature_extractor_state_bytes_counted", value=edge.feature_state_bytes()),
       dict(item="c_native_matches_python_reference", value=str(exact)), dict(item="arm_cortex_m4_object_text_bytes_measured", value=(arm["text"] if arm else "not measured")),
       dict(item="arm_cortex_m4_object_data_bytes_measured", value=(arm["data"] if arm else "not measured"))]
with open(f"{H}/../results/e4_memory.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["item", "value"]); w.writeheader(); w.writerows(mem)
os.makedirs(f"{H}/../c", exist_ok=True); open(f"{H}/../c/detector.c", "w").write(cexport.emit_c(q))
for r in rows:
    if r["test_set"] == "mixed_main" or r["model"] == "mlp": print(r["model"], r["bits"], r["test_set"], r["auc"], r["tpr_at_cal_1pct"], r["realised_fpr"], r["flag_agreement_with_float"], r["flash_bytes_weights_packed"])
print(up); print(mem)
