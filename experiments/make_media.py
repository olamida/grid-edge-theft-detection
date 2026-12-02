"""Infographic + animation for grid-edge-theft-detection. Numbers from results/*.csv. The animation is an illustration of the e3 setting
(64 customers, 6 thieves, no meter error): random inspection order is one real random draw; the ranked order reflects the CSV result that the MLP found all 6 in 6 visits."""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from media_kit import *
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
rd = lambda n: list(csv.DictReader(open(os.path.join(RES, n))))
e3 = [r for r in rd("e3_localisation.csv") if r["loss_unc"] == "0.0" and r["meter_error"] == "none" and r["n_customers"] == "64" and r["n_thieves"] == "6"][0]
RAND, MLP = float(e3["rand"]), float(e3["mlp"])
e1 = [r for r in rd("e1_detection.csv") if r["theft_type"] == "flatten_energy_preserved" and r["detector"] in ("z_self", "z_peer")]
mem = {r["item"]: r["value"] for r in rd("e4_memory.csv")}


def info():
    zs = [r for r in e1 if r["detector"] == "z_self"][0]
    infographic(os.path.join(FIG, "infographic.png"), kicker="grid-edge-theft-detection  |  smart grids",
        title="Electricity is leaving a feeder and nobody is paying for it. Which of 64 houses do you visit first?",
        story="Imagine a neighbourhood where the street's meter reads more than all the house meters add up to. Some of that gap is cable heat; some is theft. Knocking on doors at random wastes days. "
              "This lab asks how to rank households by suspicion, how much the sums at the feeder help, and how small the ranking model can be to run on a meter-sized chip.",
        steps=[("Simulate a feeder", "64 customers with daily and weekly patterns, meter errors and a few thieves who start part-way through six weeks."),
               ("Score every household", "Compare the feeder total with the meters, then rank homes by their own change in behaviour, or with a tiny neural network."),
               ("Count the visits", "How many inspections until all thieves are found, compared with picking houses at random?")],
        stats=[(f"{RAND:.0f} vs {MLP:.0f}", "inspection visits to find all 6 thieves: random order vs a ranking by the 8-bit model (no meter error)"),
               (f"{float(zs['auc']):.2f}", "detection score (AUC, 0.5 = guessing) of a simple self z-score when a thief reshapes usage but keeps total energy"),
               (f"{mem['mlp_flash_bytes_int8_storage_counted']} B", f"flash for the 8-bit model; {mem['mlp_ram_bytes_inference_counted']} B of RAM per inference")],
        caveat="Entirely synthetic feeders: no real meter data, theft patterns I chose, and an assumed 12-byte uplink frame. A ranking that works at no meter error will degrade with real meter and loss uncertainty, which the repo sweeps but cannot make real.",
        accent="coral", repo="github.com/olamida/grid-edge-theft-detection")


def anim():
    rng = np.random.default_rng(11); n = 64; th = rng.choice(n, 6, replace=False); best = None
    for s in range(300):
        o = np.random.default_rng(s).permutation(n); last = max(int(np.where(o == t)[0][0]) for t in th) + 1
        if best is None or abs(last - RAND) < abs(best[1] - RAND): best = (o, last)
    rand_order, rand_n = best; ranked = list(th) + [i for i in range(n) if i not in th]
    fig, _, _ = stage(10.4, 5.6, "Who do you visit first?", "Illustration of the 64-house, 6-thief case. Random order is one real draw; the ranked order follows the repo's result (mean 6.0 visits).")
    axs = [fig.add_axes([0.05, 0.20, 0.40, 0.58]), fig.add_axes([0.55, 0.20, 0.40, 0.58])]
    gx, gy = np.meshgrid(range(8), range(8)); gx, gy = gx.ravel(), gy.ravel(); cells = []
    for ax, ttl in zip(axs, ("Visit houses at random", "Visit in order of model suspicion")):
        ax.set_xlim(-0.7, 7.7); ax.set_ylim(7.7, -0.7); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(ttl, loc="left", fontsize=11.5, fontweight="bold")
        cells.append([ax.add_patch(FancyBboxPatch((x - 0.36, y - 0.36), 0.72, 0.72, boxstyle="round,pad=0,rounding_size=0.12", fc="#ece7db", ec="none")) for x, y in zip(gx, gy)])
    cnt = [ax.text(3.5, 8.9, "", ha="center", fontsize=13, fontweight="bold") for ax in axs]; ct = caption(fig, "")
    nf = 78
    def upd(i):
        k = int(i / 64 * rand_n * 1.0) if i < 64 else rand_n
        for a, order in enumerate((rand_order, ranked)):
            kk = k if a == 0 else min(k, 6 if True else k)
            kk = min(int(i / 64 * rand_n), rand_n) if a == 0 else min(int(i / 64 * rand_n), 6)
            found = 0
            for idx, h in enumerate(order):
                c = cells[a][h]
                if idx < kk:
                    if h in th: c.set_facecolor(ACC["coral"]); found += 1
                    else: c.set_facecolor(ACC["green"])
                else: c.set_facecolor("#ece7db")
            cnt[a].set_text(f"{kk} visits | {found} of 6 thieves found")
        ct.set_text("Green = checked, honest.  Red = thief found.  Same crew, same houses: ranking turns days into hours.")
    print("gif", render_gif(fig, upd, nf, os.path.join(FIG, "anim_inspection.gif"), fps=12, colors=48, hold_last=18))
if __name__ == "__main__": info(); anim()
