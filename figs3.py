"""Figures for the final protocol. Usage: python figs3.py dev|conf|all"""
import os, sys, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve, auc
from figstyle import *

setup()
TAG = sys.argv[1]
S = pickle.load(open(f"/home/claude/exp/stats3_{TAG}.pkl", "rb"))
FIG = f"/home/claude/exp/figs3/{TAG}"
os.makedirs(FIG, exist_ok=True)
DS, MT, MLBL, CLFS = S["DS"], S["MT"], S["MLBL"], S["CLFS"]
DEV_ = ["UHD", "HF", "MI", "SPT", "SPTF", "STL"]
L = S["L"]; F = L[L.method.isin(MT)]
P_ = "HYMS"
MC = dict(MCOL); MC["HYMS"] = CAT[0]
seq = LinearSegmentedColormap.from_list("sb", ["#f4f8fd"] + SEQ)
DC = {d: c for d, c in zip(DS, (CAT + [GRAY, INK, "#86b6ef"])[:len(DS)])}


def lab(m, long=True):
    if m == P_:
        return "HyMS-PSO (proposed)" if long else "HyMS-PSO"
    return f"{m} ({MLBL[m]})" if long else MLBL[m]


def class_donut():
    d = S["dsum"]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    w = 0.6 / len(d)
    for i, r in enumerate(d.itertuples()):
        rad = 1.0 - i * (w + 0.015)
        cnt = r.counts[::-1] if len(r.counts) == 2 else r.counts
        cols = [CAT[1], CAT[0]] if len(cnt) == 2 else CAT[:len(cnt)]
        ax.pie(cnt, radius=rad, startangle=90, counterclock=False, colors=cols,
               wedgeprops=dict(width=w, edgecolor="white", linewidth=1.5))
        ax.text(0.02, rad - w / 2, r.ds, fontsize=7.5, color="white", fontweight="bold", va="center")
    ax.legend([Patch(color=CAT[1]), Patch(color=CAT[0])], ["Positive / minority class", "Negative / majority class"],
              loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.set_aspect("equal")
    save(fig, f"{FIG}/fig_class_donut.png")


def heat_metric(metric="BAcc"):
    t = F.groupby(["method", "ds", "clf"])[metric].mean().unstack([1, 2]).reindex(MT)
    t = t[[(d, c) for d in DS for c in CLFS]]
    fig, ax = plt.subplots(figsize=(max(7, 0.36 * t.shape[1] + 2.5), 4.4))
    im = ax.imshow(t.values, cmap=seq, aspect="auto")
    ax.set_yticks(range(len(MT))); ax.set_yticklabels([lab(m) for m in MT])
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([c for _, c in t.columns], rotation=90, fontsize=7.5)
    for j, d in enumerate(DS):
        ax.text(j * 4 + 1.5, -0.9, d, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if j:
            ax.axvline(j * 4 - 0.5, color="white", lw=3)
    mx = t.values.max(0)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if abs(t.values[i, j] - mx[j]) < 1e-9:
                ax.scatter(j, i, s=20, color="white", edgecolor=INK, linewidth=0.7, zorder=3)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.outline.set_visible(False)
    cb.set_label(f"Mean test {'balanced accuracy' if metric == 'BAcc' else 'accuracy'} (%)")
    save(fig, f"{FIG}/fig_heat_{metric}.png")


def rank_bar(key, fname, xl):
    rk = pd.Series(S[key]["ranks"]).reindex(MT).sort_values()
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.barh(range(len(rk)), rk.values, color=[CAT[0] if m == P_ else GRAY for m in rk.index], height=0.62)
    ax.set_yticks(range(len(rk))); ax.set_yticklabels([lab(m, False) for m in rk.index]); ax.invert_yaxis()
    for i, v in enumerate(rk.values):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_xlabel(xl); ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{FIG}/{fname}")


def cd_diagram(key="fr_bacc", fname="fig_cd.png"):
    rk = pd.Series(S[key]["ranks"]).reindex(MT).sort_values()
    cd = S[key]["cd"]; k = len(rk)
    fig, ax = plt.subplots(figsize=(8.2, 3.2)); ax.axis("off")
    ax.hlines(1.0, 1, k, color=INK, lw=1)
    for x in range(1, k + 1):
        ax.vlines(x, 1.0, 1.06, color=INK, lw=1); ax.text(x, 1.1, str(x), ha="center", fontsize=9)
    ax.hlines(1.32, 1, 1 + cd, color=INK, lw=2); ax.vlines([1, 1 + cd], 1.28, 1.36, color=INK, lw=1.5)
    ax.text(1 + cd / 2, 1.38, f"CD = {cd:.2f}", ha="center", fontsize=9)
    half = (k + 1) // 2
    for i, (m, r) in enumerate(rk.items()):
        col = CAT[0] if m == P_ else INK
        if i < half:
            y = 0.85 - i * 0.11
            ax.plot([r, r, 0.9], [1.0, y, y], color=col, lw=1)
            ax.text(0.85, y, f"{lab(m, False)} ({r:.2f})", ha="right", va="center", fontsize=8.5, color=col)
        else:
            y = 0.85 - (k - 1 - i) * 0.11
            ax.plot([r, r, k + 0.1], [1.0, y, y], color=col, lw=1)
            ax.text(k + 0.15, y, f"({r:.2f}) {lab(m, False)}", ha="left", va="center", fontsize=8.5, color=col)
    v = rk.values; cl = []
    for i in range(k):
        j = i
        while j + 1 < k and v[j + 1] - v[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for n, (i, j) in enumerate(cl):
        ax.hlines(0.93 - n * 0.04, v[i] - 0.05, v[j] + 0.05, color=MUTED, lw=3)
    ax.set_xlim(-1.6, k + 2.6); ax.set_ylim(0.2, 1.45)
    save(fig, f"{FIG}/{fname}")


def convergence(d):
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    for m in MT[:-1] + [P_]:
        c = S["conv"][d][m]
        ax.plot(np.arange(1, len(c) + 1), c, color=MC[m], ls="-",
                lw=2.6 if m == P_ else 1.3, zorder=5 if m == P_ else 2, label=lab(m, False))
    ax.set_xlabel("Fitness evaluations (× 40)"); ax.set_ylabel("Mean best fitness (10 runs)")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, f"{FIG}/fig_conv_{d}.png")


def feat_heat():
    t = S["nsel"].pivot_table(index="method", columns="ds", values="mean").reindex(MT)[DS]
    Dm = dict(zip(S["dsum"].ds, S["dsum"].D))
    pct = t.copy()
    for d in DS:
        pct[d] = 100 * t[d] / Dm[d]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.75 * len(DS) + 3), 4.4))
    im = ax.imshow(pct.values, cmap=seq, aspect="auto", vmin=0)
    ax.set_yticks(range(len(MT))); ax.set_yticklabels([lab(m) for m in MT])
    ax.set_xticks(range(len(DS))); ax.set_xticklabels([f"{d}\n({Dm[d]})" for d in DS], fontsize=8)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            ax.text(j, i, f"{pct.values[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if pct.values[i, j] > 0.55 * np.nanmax(pct.values) else INK)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Features retained (% of D)")
    save(fig, f"{FIG}/fig_feat_heat.png")


def pareto():
    g = F.groupby(["ds", "method"]).agg(B=("BAcc", "mean"), n=("nsel", "mean"), D=("D", "first")).reset_index()
    g["ret"] = 100 * g.n / g.D
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    o = g[g.method != P_]
    ax.scatter(o.ret, o.B, s=34, color=GRAY, edgecolor="white", lw=0.8, label="Other wrappers (MT1–MT8)", zorder=2)
    h = g[g.method == P_]; ax.scatter(h.ret, h.B, s=64, color=CAT[0], edgecolor="white", label="HyMS-PSO", zorder=4)
    for r in h.itertuples():
        ax.annotate(r.ds, (r.ret, r.B), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("Features retained (% of original set, log scale)")
    from matplotlib.ticker import FuncFormatter, LogLocator
    lo_, hi_ = g.ret.min() * 0.95, g.ret.max() * 1.05
    ax.set_xticks([t for t in [1, 2, 5, 10, 15, 20, 30, 40, 50, 70, 100] if lo_ <= t <= hi_])
    ax.set_xlim(lo_, hi_)
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Mean test balanced accuracy (%)"); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8, frameon=False)
    save(fig, f"{FIG}/fig_pareto.png")


def fmt1(x): return "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")


def pval_heat():
    t = S["tests"].pivot_table(index="method", columns="ds", values="p_w_holm").reindex(MT[:-1])[DS]
    dl = S["tests"].pivot_table(index="method", columns="ds", values="diff").reindex(MT[:-1])[DS]
    if TAG == "all":
        return pval_heat_t(t, dl)
    sgn = np.sign(dl.values)
    val = -np.log10(t.clip(lower=1e-4).values) * sgn
    vm = max(2.0, np.abs(val).max())
    cm = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(max(6.4, 0.8 * len(DS) + 3), 4.2))
    im = ax.imshow(val, cmap=cm, vmin=-vm, vmax=vm, aspect="auto")
    ax.set_yticks(range(len(t))); ax.set_yticklabels([lab(m) for m in t.index])
    ax.set_xticks(range(len(DS))); ax.set_xticklabels(DS, fontsize=8.5)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            p = t.values[i, j]
            ax.text(j, i, f"{fmt1(dl.values[i, j])}{'*' if p < 0.05 else ''}", ha="center", va="center", fontsize=7,
                    color="white" if abs(val[i, j]) > 0.6 * vm else INK)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Signed −log10(Holm p): blue favours HyMS-PSO")
    save(fig, f"{FIG}/fig_pval_heat.png")


def pval_heat_t(t, dl):
    t, dl = t.T, dl.T
    val = -np.log10(t.clip(lower=1e-4).values) * np.sign(dl.values)
    vm = max(2.0, np.abs(val).max())
    cm = LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(6.6, 0.36 * len(t) + 1.6))
    im = ax.imshow(val, cmap=cm, vmin=-vm, vmax=vm, aspect="auto")
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([lab(m, False) for m in t.columns], fontsize=8.5, rotation=30, ha="right")
    ax.set_yticks(range(len(t))); ax.set_yticklabels(list(t.index), fontsize=8.5)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            p = t.values[i, j]
            ax.text(j, i, f"{fmt1(dl.values[i, j])}{'*' if p < 0.05 else ''}", ha="center", va="center", fontsize=7,
                    color="white" if abs(val[i, j]) > 0.6 * vm else INK)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(len(DEV_) - 0.5, color=INK, lw=1.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Signed −log10(Holm p): blue favours HyMS-PSO")
    save(fig, f"{FIG}/fig_pval_heat.png")


def wtl_pie():
    t = S["tests"]; v = [t.win.sum(), t.tie.sum(), t.loss.sum()]
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    wd, _ = ax.pie(v, colors=[CAT[0], "#c3c2b7", CAT[1]], startangle=90, counterclock=False,
                   wedgeprops=dict(edgecolor="white", linewidth=2))
    for w_, n, lb in zip(wd, v, ["Win", "Tie", "Loss"]):
        a = np.deg2rad((w_.theta1 + w_.theta2) / 2)
        ax.text(0.6 * np.cos(a), 0.6 * np.sin(a), f"{lb}\n{n} ({100 * n / sum(v):.1f}%)", ha="center", va="center",
                fontsize=9, fontweight="bold", color=INK if lb == "Tie" else "white")
    ax.set_aspect("equal")
    save(fig, f"{FIG}/fig_wtl.png")


def gain_box():
    data, lb = [], []
    for m in MT[:-1]:
        a = F[F.method == P_].sort_values(["ds", "clf", "run"]).BAcc.values
        b = F[F.method == m].sort_values(["ds", "clf", "run"]).BAcc.values
        data.append(a - b); lb.append(lab(m, False))
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color=INK),
                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=GRAY, markeredgecolor="none"))
    for b in bp["boxes"]:
        b.set_facecolor("#cde2fb"); b.set_edgecolor(CAT[0])
    ax.scatter(range(1, len(data) + 1), [np.mean(x) for x in data], marker="D", s=24, color=CAT[0], zorder=3, label="Mean")
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xticks(range(1, len(lb) + 1)); ax.set_xticklabels(lb, fontsize=8.5)
    ax.set_ylabel("BAcc of HyMS-PSO minus competitor (pp)"); ax.yaxis.grid(True); ax.set_axisbelow(True); ax.legend()
    save(fig, f"{FIG}/fig_gain_box.png")


def vs_af():
    v = S["vs_af"]; af = S["af"]
    rows = []
    for d in DS:
        bc = S["bestclf"][d]
        r = v[(v.ds == d) & (v.clf == bc)].iloc[0]
        b = af[af.ds == d].sort_values("BAcc").iloc[-1]
        rows.append((d, r.m, r.af, 100 * b.BAcc, b.clf, bc))
    fig, ax = plt.subplots(figsize=(max(7, 0.85 * len(DS) + 2), 4.0))
    x = np.arange(len(DS)); w = 0.26
    for k, (col, lb) in enumerate([(CAT[0], "HyMS-PSO subset (best classifier)"), ("#86b6ef", "Same classifier, all features"),
                                   (GRAY, "Best all-feature model")]):
        ax.bar(x + (k - 1) * (w + 0.02), [r[k + 1] for r in rows], w, color=col, label=lb)
    ax.set_xticks(x); ax.set_xticklabels([f"{r[0]}\n{r[5]} | {r[4]}" for r in rows], fontsize=7.5)
    lo = min(min(r[1:4]) for r in rows); ax.set_ylim(max(0, lo - 10), 100)
    ax.set_ylabel("Mean test balanced accuracy (%)"); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, f"{FIG}/fig_vs_af.png")
    return rows


def radar():
    ms = ["Acc", "Prec", "Rec", "Spec", "F1", "AUC", "BAcc"]
    a = F[F.method == P_].groupby("ds")[ms].mean().mean()
    b = L[(L.method == "AF") & L.clf.isin(CLFS)].groupby("ds")[ms].mean().mean()
    ang = np.linspace(0, 2 * np.pi, len(ms), endpoint=False).tolist()
    fig, ax = plt.subplots(figsize=(5.4, 5.4), subplot_kw=dict(polar=True))
    for vals, col, lb in [(a, CAT[0], "HyMS-PSO subsets"), (b, CAT[1], "All features")]:
        vv = vals.values.tolist() + [vals.values[0]]
        ax.plot(ang + [ang[0]], vv, color=col, lw=2, label=lb); ax.fill(ang + [ang[0]], vv, color=col, alpha=0.12)
    ax.set_xticks(ang); ax.set_xticklabels(["Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "AUC", "Bal. acc."])
    ax.set_ylim(np.floor(min(a.min(), b.min()) / 5) * 5 - 5, 100); ax.tick_params(axis="y", labelsize=7); ax.grid(color=GRID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=8)
    save(fig, f"{FIG}/fig_radar.png")
    return a, b


def roc():
    fig, ax = plt.subplots(figsize=(5.6, 5.3)); grid = np.linspace(0, 1, 201); out = {}
    for d in DS:
        if S["roc"][d][0][1] is None:
            continue
        tp, au = [], []
        for y, s, _ in S["roc"][d]:
            f_, t_, _ = roc_curve(y, s); tp.append(np.interp(grid, f_, t_)); tp[-1][0] = 0; au.append(auc(f_, t_))
        m = np.mean(tp, 0); m[-1] = 1; out[d] = (np.mean(au), np.std(au))
        ax.plot(grid, m, color=DC[d], lw=2, label=f"{d} ({S['bestclf'][d]}), AUC = {np.mean(au):.3f}")
    ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right", fontsize=8)
    ax.set_aspect("equal")
    save(fig, f"{FIG}/fig_roc.png")
    return out


ABN = {"Full": "Full HyMS-PSO", "H1_no_RGI": "H1: no C1", "H2_no_VTF": "H2: no C2", "H3_no_MLS": "H3: no C3",
       "H4_no_STR": "H4: no C4", "H5_no_C5": "H5: no C5"}


def ablation():
    A = S["abl"]
    g = A.pivot_table(index="cfg", columns="ds", values="BAcc").reindex(list(ABN))[DS]
    fig, ax = plt.subplots(figsize=(max(7.5, 0.9 * len(DS) + 2), 4.0))
    x = np.arange(len(DS)); w = 0.13
    cols = [CAT[0], CAT[1], CAT[2], CAT[3], CAT[6], CAT[4]]
    for i, c in enumerate(ABN):
        ax.bar(x + (i - 2.5) * w, g.loc[c].values, w * 0.92, color=cols[i], label=ABN[c])
    ax.set_xticks(x); ax.set_xticklabels(DS, fontsize=8.5)
    ax.set_ylim(max(0, np.nanmin(g.values) - 8), min(100, np.nanmax(g.values) + 4))
    ax.set_ylabel("Mean test balanced accuracy (%)"); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(ncol=6, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, f"{FIG}/fig_ablation.png")
    return g


def time_donut():
    srch = F[F.clf == "SVM"]; t = srch.groupby("method").time.sum().reindex(MT)
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    wd, _ = ax.pie(t.values, colors=[MC[m] for m in MT], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
    for w_, m, v in zip(wd, MT, t.values):
        a = np.deg2rad((w_.theta1 + w_.theta2) / 2)
        ax.text(1.27 * np.cos(a), 1.27 * np.sin(a), f"{lab(m, False)}\n{100 * v / t.sum():.1f}%", ha="center", va="center", fontsize=8)
    ax.text(0, 0, f"Total search time\n{t.sum() / 60:.0f} CPU-min", ha="center", va="center", fontsize=9)
    ax.set_aspect("equal")
    save(fig, f"{FIG}/fig_time_donut.png")
    return t


if __name__ == "__main__":
    out = {}
    rank_bar("fr_bacc", "fig_rank_bacc.png", "Mean Friedman rank, test balanced accuracy (lower is better)")
    cd_diagram()
    if TAG == "all":
        rank_bar("fr_fit_s", "fig_rank_fit.png", "Mean Friedman rank, best fitness (lower is better)")
        pval_heat(); wtl_pie(); pareto()
    if TAG != "all":
        class_donut(); heat_metric("BAcc")
        rank_bar("fr_fit_s", "fig_rank_fit.png", "Mean Friedman rank, best fitness (lower is better)")
        rank_bar("fr_nsel", "fig_rank_nsel.png", "Mean Friedman rank, subset size (lower is better)")
        feat_heat(); pareto(); pval_heat(); wtl_pie(); gain_box()
        out["vs_af"] = vs_af(); out["abl"] = ablation(); out["time"] = time_donut()
        conv_ds = DS if TAG == "dev" else [d for d in ["COLON", "LEUK", "PROS"] if d in DS]
        for d in conv_ds:
            convergence(d)
        if TAG == "dev":
            out["radar"] = radar(); out["roc"] = roc()
    pickle.dump(out, open(f"/home/claude/exp/figout3_{TAG}.pkl", "wb"))
    print("figs", TAG)
