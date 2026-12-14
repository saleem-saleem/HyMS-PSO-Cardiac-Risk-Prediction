"""Figures for the Heart Failure survival analysis (one chart per file)."""
import pickle, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import *

setup()
H = pickle.load(open("/home/claude/exp/hf_surv.pkl", "rb"))
OUT = "/home/claude/exp/figs4/surv"
import os; os.makedirs(OUT, exist_ok=True)
NICE = {"ejection_fraction": "Ejection fraction", "serum_creatinine": "Serum creatinine", "age": "Age",
        "high_blood_pressure": "High blood pressure", "anaemia": "Anaemia", "serum_sodium": "Serum sodium",
        "creatinine_phosphokinase": "CPK", "platelets": "Platelets", "diabetes": "Diabetes", "sex": "Sex (male)",
        "smoking": "Smoking"}
BLUE, ORANGE = CAT[0], CAT[1]

# 1 selection frequency (lollipop)
f = H["freq"].sort_values()
fig, ax = plt.subplots(figsize=(5.8, 4.0))
cols = [BLUE if v >= 0.5 else GRAY for v in f.values]
ax.hlines(range(len(f)), 0, 100 * f.values, color=cols, lw=2)
ax.scatter(100 * f.values, range(len(f)), s=70, color=cols, zorder=3, edgecolor="white", lw=1.5)
for i, v in enumerate(f.values):
    ax.text(100 * v + 3, i, f"{100 * v:.0f}%", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(f))); ax.set_yticklabels([NICE[c] for c in f.index])
ax.axvline(50, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.set_xlim(0, 112); ax.set_xlabel("Selected in the ten runs (%)")
ax.xaxis.grid(True); ax.set_axisbelow(True)
save(fig, f"{OUT}/fig_hf_freq.png")

# 2 forest plot (univariate Cox)
u = H["uni"].copy().iloc[::-1]
sig = set(H["sig"])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for i, r in enumerate(u.itertuples()):
    c = BLUE if r.feature in sig else (INK if r.p < 0.05 else GRAY)
    ax.hlines(i, r.lo, r.hi, color=c, lw=2)
    ax.scatter(r.hr, i, marker="s", s=48, color=c, zorder=3)
    ax.text(1.03, i, f"{r.hr:.2f} ({r.lo:.2f}–{r.hi:.2f})", va="center", fontsize=8, color=INK, transform=ax.get_yaxis_transform())
    ax.text(1.36, i, "<0.001" if r.p < 0.001 else f"{r.p:.3f}", va="center", fontsize=8, color=INK, transform=ax.get_yaxis_transform())
ax.axvline(1, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.set_yticks(range(len(u))); ax.set_yticklabels([f"{NICE[c]} ({un})" for c, un in zip(u.feature, u.unit)], fontsize=8.5)
ax.set_xscale("log"); ax.set_xlim(0.4, 3.0)
ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.text(1.03, len(u) - 0.2, "HR (95% CI)", fontsize=8.5, fontweight="bold", va="bottom", transform=ax.get_yaxis_transform())
ax.text(1.36, len(u) - 0.2, "p", fontsize=8.5, fontweight="bold", va="bottom", transform=ax.get_yaxis_transform())
ax.set_xlabel("Hazard ratio (univariate Cox, log scale)")
ax.set_ylim(-0.7, len(u) + 0.3)
save(fig, f"{OUT}/fig_hf_forest.png")

# 3 Kaplan-Meier by cross-validated risk group
fig, ax = plt.subplots(figsize=(6.2, 4.6))
for lab, c in [("Low risk", BLUE), ("High risk", ORANGE)]:
    k = H["km"][lab]
    ax.step(k["t"], k["s"], where="post", color=c, lw=2, label=f"{lab} (n = {k['n']}, deaths = {k['d']})")
    ax.fill_between(k["t"], k["lo"], k["hi"], step="post", color=c, alpha=0.13, lw=0)
ax.set_ylim(0, 1.02); ax.set_xlim(0, 290)
ax.set_xlabel("Follow-up (days)"); ax.set_ylabel("Survival probability")
ax.yaxis.grid(True); ax.set_axisbelow(True)
chi, p = H["logrank"]
ax.text(8, 0.08, f"Log-rank χ² = {chi:.1f}, p < 0.001\nHR (high vs low) = {H['hr_grp']['exp(coef)']:.2f} "
        f"({H['hr_grp']['exp(coef) lower 95%']:.2f}–{H['hr_grp']['exp(coef) upper 95%']:.2f})", fontsize=8.5)
ax.legend(loc="lower left", bbox_to_anchor=(0, 0.18), fontsize=8.5)
# numbers at risk
ts = [0, 50, 100, 150, 200, 250]
ax.text(-12, -0.205, "Number at risk", fontsize=8, color=INK, ha="right", fontweight="bold", clip_on=False)
for j, (lab, c) in enumerate([("Low risk", BLUE), ("High risk", ORANGE)]):
    ax.text(-12, -0.27 - 0.065 * j, lab, ha="right", fontsize=8, color=c, clip_on=False)
    for t in ts:
        ax.text(t, -0.27 - 0.065 * j, str(H["km"][lab]["at_risk"][t]), ha="center", fontsize=8, color=c, clip_on=False)
ax.xaxis.set_label_coords(0.5, -0.1)
save(fig, f"{OUT}/fig_hf_km.png")

# 4 time-dependent ROC
fig, ax = plt.subplots(figsize=(4.8, 4.6))
for (h, v), c in zip(H["troc"].items(), [CAT[2], BLUE, ORANGE]):
    ax.plot(v["fpr"], v["tpr"], color=c, lw=2, label=f"{h}: AUC = {v['auc']:.3f}")
ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 3)))
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_aspect("equal")
ax.legend(loc="lower right", fontsize=8.5)
save(fig, f"{OUT}/fig_hf_troc.png")

# 5 calibration at 3 and 6 months
for h in ["3 months", "6 months"]:
    c_ = H["calib"][h]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 3)), label="Perfect calibration")
    ax.errorbar(c_.pred, c_.obs, yerr=[c_.obs - c_.lo, c_.hi - c_.obs], fmt="o-", color=BLUE, ms=7, lw=1.6,
                capsize=3, mec="white", mew=1.2, label="HyMS-PSO signature (Cox)")
    lo = min(c_.pred.min(), c_.lo.min()) - 0.05
    ax.set_xlim(max(0, lo), 1); ax.set_ylim(max(0, lo), 1)
    ax.set_xlabel(f"Predicted {h} survival"); ax.set_ylabel(f"Observed {h} survival (Kaplan–Meier)")
    ax.legend(loc="upper left", fontsize=8.5); ax.set_aspect("equal")
    save(fig, f"{OUT}/fig_hf_calib_{h.split()[0]}m.png")

# 6 nomogram
N = H["nomo"]; sig = H["sig"]
contrib = {}
for c in sig:
    lo, hi = N["ranges"][c]
    xs = np.linspace(lo, hi, 200)
    z = (xs - N["mean"][c]) / N["sd"][c] if c in N["cont"] else xs
    contrib[c] = (xs, N["coef"][c] * z)
mins = {c: contrib[c][1].min() for c in sig}
span = max(contrib[c][1].max() - contrib[c][1].min() for c in sig)
pts = lambda c, v: 100 * (v - mins[c]) / span
fig, ax = plt.subplots(figsize=(7.4, 4.2))
rows = ["Points"] + [NICE[c] for c in sig] + ["Total points"] + [f"{h} survival" for h in N["base"]]
yy = {r: len(rows) - 1 - i for i, r in enumerate(rows)}


def axis_line(y, x0, x1, ticks, labels):
    ax.hlines(y, x0, x1, color=INK, lw=1)
    for t, l in zip(ticks, labels):
        ax.vlines(t, y, y + 0.12, color=INK, lw=1)
        ax.text(t, y + 0.18, l, ha="center", va="bottom", fontsize=7.5)


axis_line(yy["Points"], 0, 100, np.arange(0, 101, 10), [str(v) for v in range(0, 101, 10)])
for c in sig:
    xs, v = contrib[c]
    lo, hi = N["ranges"][c]
    tk = np.unique(np.round(np.linspace(lo, hi, 7), 1 if hi < 20 else 0))
    z = (tk - N["mean"][c]) / N["sd"][c]
    p = pts(c, N["coef"][c] * z)
    axis_line(yy[NICE[c]], p.min(), p.max(), p, [f"{t:g}" for t in tk])
tot_max = sum(pts(c, contrib[c][1]).max() for c in sig)
axis_line(yy["Total points"], 0, tot_max, np.arange(0, tot_max + 1, 20), [str(int(v)) for v in np.arange(0, tot_max + 1, 20)])
lp_of_total = lambda T: T * span / 100 + sum(mins.values())
for h, s0 in N["base"].items():
    probs = [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    xs = []
    for pr in probs:
        lp = np.log(np.log(pr) / np.log(s0))
        T = (lp - sum(mins.values())) * 100 / span
        xs.append(T)
    ok = [(x, p_) for x, p_ in zip(xs, probs) if 0 <= x <= tot_max]
    if ok:
        axis_line(yy[f"{h} survival"], min(x for x, _ in ok), max(x for x, _ in ok), [x for x, _ in ok],
                  [f"{p_:.2f}" for _, p_ in ok])
ax.set_yticks([yy[r] for r in rows]); ax.set_yticklabels(rows, fontsize=8.5)
for s in ["left", "bottom"]:
    ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.set_xticks([])
ax.set_xlim(-4, max(104, tot_max + 4)); ax.set_ylim(-0.6, len(rows) - 0.3)
save(fig, f"{OUT}/fig_hf_nomogram.png")
print("surv figs done")
