import csv, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = f"{H}/../results"; F = f"{H}/../figures"; os.makedirs(F, exist_ok=True)
rd = lambda n: list(csv.DictReader(open(f"{R}/{n}.csv")))
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY, RED = "#2a6f97", "#d97706", "#1b7f5c", "#6b7280", "#b4232c"


def heat(ax, M, xl, yl, title, fmt="{:.2f}"):
    im = ax.imshow(M, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, fontsize=8.5); ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl, fontsize=8.5)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; ax.text(j, i, "" if np.isnan(v) else fmt.format(v), ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    ax.set_title(title, loc="left"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    return im


# ---------------- hero
e1 = rd("e1_detection"); e2 = rd("e2_balance_sensitivity"); e3 = rd("e3_localisation")
types = ["constant_fraction", "hours_zero", "intermittent", "flatten", "flatten_energy_preserved", "constant_fraction_mild"]
tl = ["constant\nfraction", "hours\nzeroed", "intermittent\nbypass", "profile\nflattening", "flatten,\nenergy kept*", "constant\n5-15 %*"]
dets = ["balance", "z_self", "z_peer", "z_peer_roll", "lr_float", "mlp_float", "mlp_int8"]
dl = ["feeder balance (feeder level)", "z-score vs own history", "z-score vs peers", "rolling z-score vs peers", "logistic regression", "MLP 8-8-1 float", "MLP 8-8-1 int8"]
M = np.array([[float(next(r for r in e1 if r["theft_type"] == t and r["detector"] == d)["detect_rate"]) for t in types] for d in dets])
fig = plt.figure(figsize=(15.5, 9.2), constrained_layout=True)
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1])
ax = fig.add_subplot(gs[:, 0]); im = heat(ax, M, tl, dl, "A. Detection rate at 1 % false-alarm rate, by theft mechanism\n(thresholds from separate calibration feeders; 20 test feeders, 6 thieves of 60)")
ax.axvline(3.5, color="white", lw=4)
fig.colorbar(im, ax=ax, shrink=0.6, location="bottom", pad=0.03, label="detection rate  (* = stress case, not among the four trained mechanisms / only 5-15 % stolen)")
lus = [0.0, 0.1, 0.2, 0.5, 1.0]; sms = [0.0, 0.005, 0.01, 0.02, 0.05]
M2 = np.array([[float(next(r for r in e2 if float(r["true_loss_unc"]) == lu and float(r["meter_sigma"]) == sm and r["tolerance_mode"] == "matched")["detect_k6"]) for sm in sms] for lu in lus])
ax2 = fig.add_subplot(gs[0, 1]); heat(ax2, M2, [f"{s*100:g} %" for s in sms], [f"{l*100:g} %" for l in lus],
                                      "B. Feeder balance test: detection of 6 constant-fraction thieves\n(tolerance set from the true error budget)")
ax2.set_xlabel("meter gain error (std, head and customer meters)"); ax2.set_ylabel("technical-loss uncertainty (+-)")
ax3 = fig.add_subplot(gs[1, 1])
sel = lambda lu, me: sorted([r for r in e3 if float(r["loss_unc"]) == lu and r["meter_error"] == me], key=lambda r: int(r["n_thieves"]))
ks = [int(r["n_thieves"]) for r in sel(0.2, "baseline")]
for key, lab, c, ls in (("rand", "random inspection", GREY, "-"), ("zpeer", "rank by peer z-score", ORANGE, "-"), ("mlp", "rank by MLP score", BLUE, "-")):
    y = [float(r[key]) for r in sel(0.2, "baseline")]; ax3.plot(ks, y, ls, color=c, marker="o", ms=4, label=lab)
y = [float(r["gt_insp"]) for r in sel(0.2, "baseline")]; ax3.plot(ks, y, "--", color=RED, marker="s", ms=4, label="bisection, +-20 % loss unc. (finds only some)")
y = [float(r["gt_insp"]) for r in sel(0.0, "none")]; ax3.plot(ks, y, "--", color=GREEN, marker="s", ms=4, label="bisection, noise-free meters (finds all)")
ax3.set_xscale("log"); ax3.set_ylim(-1, 66); ax3.set_xticks(ks); ax3.set_xticklabels(ks); ax3.set_xlabel("number of thieves among 64 customers"); ax3.set_ylabel("site inspections")
ax3.set_title("C. Inspections until all thieves found (rank, random)\nor used in total (bisection; recall in Fig. 2)", loc="left")
ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
fig.savefig(f"{F}/fig_hero.png", dpi=160)

# ---------------- localisation detail
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
cfgs = [(0.0, "none", "loss unc. 0, meter error 0", GREEN), (0.0, "baseline", "loss unc. 0, baseline meter error", BLUE), (0.2, "baseline", "loss unc. +-20 %, baseline", ORANGE), (0.5, "baseline", "loss unc. +-50 %, baseline", RED)]
for lu, me, lab, c in cfgs:
    rr = sel(lu, me); ax[0].plot(ks, [float(r["gt_rec"]) for r in rr], marker="o", ms=4, color=c, label=lab)
    ax[1].plot(ks, [float(r["gt_reads"]) for r in rr], marker="o", ms=4, color=c)
ax[0].set_xscale("log"); ax[1].set_xscale("log")
for a in ax: a.set_xticks(ks); a.set_xticklabels(ks); a.set_xlabel("number of thieves among 64 customers")
ax[0].set_ylabel("share of thieves found by bisection"); ax[0].set_ylim(0, 1.05); ax[0].set_title("Recall of adaptive bisection", loc="left")
ax[1].set_ylabel("sub-feeder balance reads"); ax[1].set_title("Remote reads used by bisection", loc="left")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
fig.savefig(f"{F}/fig_localisation.png", dpi=160)

# ---------------- edge: bit-width + uplink
e4 = rd("e4_quantisation"); up = rd("e4_uplink")
bits = ["float32", "8", "6", "5", "4", "3", "2"]; xs = np.arange(len(bits))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.2, 1]})
for model, c in (("mlp", BLUE), ("lr", ORANGE)):
    for ts, ls, mk in (("mixed_main", "-", "o"), ("mild_stress", "--", "s")):
        rows = [next((r for r in e4 if r["model"] == model and r["bits"] == b and r["test_set"] == ts), None) for b in bits]
        if rows[0] is None: continue
        ax[0].plot(xs, [float(r["tpr_at_cal_1pct"]) for r in rows], ls, color=c, marker=mk, ms=4,
                   label=f"{'MLP 8-8-1' if model=='mlp' else 'logistic reg.'}, {'four main mechanisms' if ts=='mixed_main' else '5-15 % under-reporting'}")
ax[0].set_xticks(xs); ax[0].set_xticklabels(bits); ax[0].set_xlabel("weight and activation bits"); ax[0].set_ylabel("detection rate at 1 % false-alarm rate")
ax[0].set_ylim(-0.03, 1.05); ax[0].set_title("Accuracy vs integer bit-width", loc="left")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
pol = ["raw_each_reading", "raw_daily_batch", "daily_features", "flags_only"]; pl = ["raw, one msg\nper reading", "raw, one msg\nper day", "daily features\n(8 x int8)", "flags only"]
for off, ov, c, lab in ((-0.2, "12", BLUE, "12 B framing per message"), (0.2, "0", GREY, "no framing")):
    v = [float(next(r for r in up if r["policy"] == p and r["overhead_B"] == ov)["bytes_per_meter_day"]) for p in pol]
    ax[1].bar(np.arange(4) + off, v, 0.38, color=c, label=lab)
    for i, x in enumerate(v): ax[1].text(i + off, x * 1.15, f"{x:g}", ha="center", fontsize=7.5)
ax[1].set_yscale("log"); ax[1].set_ylim(0.002, 3000); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(pl, fontsize=8.5); ax[1].set_ylabel("uplink bytes per meter per day")
ax[1].set_title("Uplink per meter per day (assumed framing)", loc="left"); ax[1].legend(loc="upper right", fontsize=8, frameon=False)
fig.savefig(f"{F}/fig_edge.png", dpi=160)
