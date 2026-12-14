"""Additional and restyled figures for the expanded Results (one chart per file, no titles).
Usage: python3 figs4.py [part ...]   parts: base, extra, rob, scal"""
import os, sys, pickle, glob
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from figstyle import *

setup()
OUT = "/home/claude/exp/figs4"
for s in ["main", "cm", "calib"]:
    os.makedirs(f"{OUT}/{s}", exist_ok=True)
S = pickle.load(open("/home/claude/exp/stats3_all.pkl", "rb"))
SD = pickle.load(open("/home/claude/exp/stats3_dev.pkl", "rb")); SC = pickle.load(open("/home/claude/exp/stats3_conf.pkl", "rb"))
DS, MT, MLBL = S["DS"], S["MT"], S["MLBL"]
P_ = "HYMS"; COMP = MT[:-1]
lab = lambda m: "HyMS-PSO" if m == P_ else MLBL[m]
BLUE, ORANGE = CAT[0], CAT[1]
DEV = ["UHD", "HF", "MI", "SPT", "SPTF", "STL"]
parts = sys.argv[1:] or ["base", "extra", "rob", "scal"]


def lollipop(vals, fname, xlabel, lower_better=True, fmt="{:.2f}", ref=None):
    v = vals.sort_values(ascending=not lower_better)[::-1]
    fig, ax = plt.subplots(figsize=(5.8, 0.42 * len(v) + 1.0))
    cols = [BLUE if m == P_ else GRAY for m in v.index]
    x0 = ref if ref is not None else (min(v.min(), 0) if not lower_better else 0)
    ax.hlines(range(len(v)), x0, v.values, color=cols, lw=2)
    ax.scatter(v.values, range(len(v)), s=[110 if m == P_ else 60 for m in v.index], color=cols, zorder=3,
               edgecolor="white", lw=1.5)
    for i, (m, x) in enumerate(v.items()):
        ax.text(x + 0.012 * (v.max() - x0 + 1e-9) * 3, i, fmt.format(x), va="center", fontsize=8.5,
                color=BLUE if m == P_ else INK, fontweight="bold" if m == P_ else "normal")
    ax.set_yticks(range(len(v))); ax.set_yticklabels([lab(m) for m in v.index])
    for t, m in zip(ax.get_yticklabels(), v.index):
        if m == P_:
            t.set_color(BLUE); t.set_fontweight("bold")
    ax.set_xlabel(xlabel); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlim(x0, v.max() + 0.16 * (v.max() - x0))
    save(fig, f"{OUT}/main/{fname}")


# ====================================================================== base (from stats)
if "base" in parts:
    lollipop(pd.Series(S["fr_fit_s"]["ranks"]), "fig_rank_fit.png", "Mean Friedman rank on search fitness (lower is better)")
    lollipop(pd.Series(S["fr_nsel"]["ranks"]), "fig_rank_nsel.png", "Mean Friedman rank on subset size (lower is better)")
    lollipop(pd.Series(S["fr_bacc"]["ranks"]), "fig_rank_bacc.png", "Mean Friedman rank on test balanced accuracy (lower is better)")

    # balanced-accuracy heat map, coloured by rank within each dataset
    F = S["L"][S["L"].method.isin(MT)]
    bds = F.groupby(["ds", "method"]).BAcc.mean().unstack()[MT].reindex(DS)
    rk = bds.rank(axis=1, ascending=False)
    cm = LinearSegmentedColormap.from_list("seq", SEQ[::-1][:6] + ["#eef4fc"])
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    ax.imshow(rk.values, cmap=cm, vmin=1, vmax=9, aspect="auto")
    for i in range(rk.shape[0]):
        for j in range(rk.shape[1]):
            ax.text(j, i, f"{bds.values[i, j]:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if rk.values[i, j] <= 3 else INK, fontweight="bold" if MT[j] == P_ else "normal")
    ax.set_xticks(range(len(MT))); ax.set_xticklabels([lab(m) for m in MT], rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(DS))); ax.set_yticklabels(DS, fontsize=8.5)
    ax.axhline(len(DEV) - 0.5, color="white", lw=3)
    ax.add_patch(plt.Rectangle((len(MT) - 1.5, -0.5), 1, len(DS), fill=False, ec=INK, lw=1.6))
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(1, 9)); cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Rank within dataset (1 = best)"); cb.outline.set_visible(False); cb.ax.invert_yaxis()
    save(fig, f"{OUT}/main/fig_bacc_heat.png")

    # distribution of per-dataset differences (strip + box), one row per competitor
    T = S["tests"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for i, m in enumerate(COMP):
        d = T[T.method == m]["diff"].values
        ax.boxplot(d, positions=[i], vert=False, widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#eef4fc", edgecolor=SEQ[3]), medianprops=dict(color=SEQ[5], lw=2),
                   whiskerprops=dict(color=SEQ[3]), capprops=dict(color=SEQ[3]))
        jit = np.random.default_rng(i).uniform(-0.18, 0.18, len(d))
        ax.scatter(d, i + jit, s=18, color=np.where(d > 0, BLUE, ORANGE), alpha=0.85, zorder=3, edgecolor="white", lw=0.5)
        ax.scatter(d.mean(), i, marker="D", s=46, color=INK, zorder=4)
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(range(len(COMP))); ax.set_yticklabels([lab(m) for m in COMP])
    ax.set_xlabel("Balanced-accuracy difference per dataset, HyMS-PSO minus competitor (pp)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_diff_strip.png")

    # win/tie/loss donut (pooled)
    v = [T.win.sum(), T.tie.sum(), T.loss.sum()]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    wd, _ = ax.pie(v, colors=[BLUE, "#d6d5cc", ORANGE], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.36, edgecolor="white", linewidth=2.5))
    for w_, n, lb in zip(wd, v, ["Win", "Tie", "Loss"]):
        a = np.deg2rad((w_.theta1 + w_.theta2) / 2)
        ax.text(1.36 * np.cos(a), 1.3 * np.sin(a), f"{lb}\n{n:,} ({100 * n / sum(v):.1f}%)", ha="center", va="center", fontsize=9)
    ax.text(0, 0, f"{sum(v):,}\npaired values", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_aspect("equal")
    save(fig, f"{OUT}/main/fig_wtl_donut.png")

    # ablation: diverging bars of the change (variant minus full) per component and set
    ABN = ["H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]
    labs = ["Without C1", "Without C2", "Without C3", "Without C4", "Without C5"]
    dd = SD["abl"].groupby("cfg").d_bacc.mean(); dc = SC["abl"].groupby("cfg").d_bacc.mean()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    y = np.arange(len(ABN))
    ax.barh(y - 0.19, [-dd[c] for c in ABN], height=0.36, color=CAT[2], label="Development set")
    ax.barh(y + 0.19, [-dc[c] for c in ABN], height=0.36, color=BLUE, label="Confirmation set")
    for i, c in enumerate(ABN):
        for off, v_ in [(-0.19, -dd[c]), (0.19, -dc[c])]:
            ax.text(v_ + (0.03 if v_ >= 0 else -0.03), i + off, f"{v_:+.2f}".replace("-", "−"), va="center",
                    ha="left" if v_ >= 0 else "right", fontsize=8)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.invert_yaxis()
    ax.set_xlabel("Change in mean test balanced accuracy when the component is removed (pp)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    ax.set_xlim(-1.25, 1.0); ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_ablation_div.png")

    # ablation: subset size per component on the confirmation set
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ns = SC["abl"].groupby("cfg").nsel.mean()
    order = ["Full"] + ABN
    ax.barh(range(len(order)), [ns[c] for c in order], color=[BLUE] + [GRAY] * 5, height=0.6)
    for i, c in enumerate(order):
        ax.text(ns[c] + 10, i, f"{ns[c]:.0f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(["Full HyMS-PSO"] + labs); ax.invert_yaxis()
    ax.set_xlabel("Mean number of selected features, confirmation set"); ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_ablation_size.png")

    # time ratio lollipop
    tim = S["time"].pivot_table(index="ds", columns="method", values="time")[MT].reindex(DS)
    ratio = (tim[P_] / tim[COMP].median(axis=1)).sort_values()
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    cols = [BLUE if r < 1 else ORANGE for r in ratio.values]
    ax.hlines(range(len(ratio)), 1, ratio.values, color=cols, lw=2)
    ax.scatter(ratio.values, range(len(ratio)), s=60, color=cols, zorder=3, edgecolor="white", lw=1.2)
    ax.axvline(1, color=INK, lw=1)
    ax.set_yticks(range(len(ratio))); ax.set_yticklabels(ratio.index, fontsize=8.5)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Search time of HyMS-PSO / median search time of the other wrappers (log scale)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_time_ratio.png")
    print("base done")

# ====================================================================== extra (training/test, CM, calibration, stability)
if "extra" in parts and os.path.exists("/home/claude/exp/extra.pkl"):
    X = pickle.load(open("/home/claude/exp/extra.pkl", "rb"))
    rows = X["rows"]
    # stability (Nogueira) dot plot: per-dataset dots + mean
    st = X["stab"]
    mean = st.groupby("method").stab.mean().reindex(MT).sort_values()
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    for i, m in enumerate(mean.index):
        v = st[st.method == m].stab.values
        jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(v))
        ax.scatter(v, i + jit, s=16, color=BLUE if m == P_ else GRAY, alpha=0.55, edgecolor="none")
        ax.scatter(mean[m], i, marker="D", s=70 if m == P_ else 44, color=BLUE if m == P_ else INK, zorder=3,
                   edgecolor="white", lw=1)
        ax.text(1.02, i, f"{mean[m]:.3f}", va="center", fontsize=8.5, transform=ax.get_yaxis_transform(),
                color=BLUE if m == P_ else INK, fontweight="bold" if m == P_ else "normal")
    ax.set_yticks(range(len(mean))); ax.set_yticklabels([lab(m) for m in mean.index])
    for t, m in zip(ax.get_yticklabels(), mean.index):
        if m == P_:
            t.set_color(BLUE); t.set_fontweight("bold")
    ax.set_xlabel("Selection stability across ten runs (Nogueira index; dots = datasets, diamond = mean)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_stability.png")

    # evaluations needed to reach the final best fitness
    e = X["ev2b"].groupby("method").evals.mean().reindex(MT)
    lollipop(e, "fig_evals_to_best.png", "Mean fitness evaluations until the final best subset is found", fmt="{:,.0f}")

    # training vs test balanced accuracy (dumbbell; mean over runs and classifiers)
    g = rows.groupby(["ds", "set"])[["train", "test"]].mean().unstack()
    order = g[("test", "HYMS")].sort_values().index
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    for i, d in enumerate(order):
        for off, s_, c in [(-0.17, "ALLF", GRAY), (0.17, "HYMS", BLUE)]:
            tr, te = 100 * g.loc[d, ("train", s_)], 100 * g.loc[d, ("test", s_)]
            ax.hlines(i + off, te, tr, color=c, lw=1.6, alpha=0.8)
            ax.scatter(te, i + off, s=40, color=c, zorder=3, edgecolor="white", lw=1)
            ax.scatter(tr, i + off, s=40, color="white", edgecolor=c, lw=1.6, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8.5)
    ax.set_xlabel("Balanced accuracy (%): filled = test, open = training")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=1.6, label="HyMS-PSO subset"),
                       Line2D([], [], color=GRAY, marker="o", lw=1.6, label="All features")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_train_test.png")

    # model size (parameters) per classifier: HyMS subset vs all features (median over datasets)
    pr = rows.groupby(["ds", "clf", "set"]).params.mean().unstack().groupby(level=1).median().reindex(["SVM", "KNN", "DT", "RF"])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    y = np.arange(4)
    ax.barh(y - 0.19, pr["ALLF"], height=0.36, color=GRAY, label="All features")
    ax.barh(y + 0.19, pr["HYMS"], height=0.36, color=BLUE, label="HyMS-PSO subset")
    for i in range(4):
        for off, v_ in [(-0.19, pr["ALLF"].iloc[i]), (0.19, pr["HYMS"].iloc[i])]:
            ax.text(v_ * 1.08, i + off, f"{v_:,.0f}", va="center", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(30, pr.values.max() * 5)
    ax.set_yticks(y); ax.set_yticklabels(["SVM", "k-NN", "Decision tree", "Random forest"]); ax.invert_yaxis()
    ax.set_xlabel("Number of model parameters (median over datasets, log scale)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, f"{OUT}/main/fig_params.png")

    # confusion matrices (pooled over ten runs; row-normalised), one file per dataset
    cmap = LinearSegmentedColormap.from_list("b", ["#f5f8fd"] + SEQ)
    for d, cm_ in X["cms"].items():
        cmn = cm_ / cm_.sum(1, keepdims=True)
        k = cm_.shape[0]
        fig, ax = plt.subplots(figsize=(1.0 * k + 2.0, 1.0 * k + 1.6))
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cm_[i, j]}\n{100 * cmn[i, j]:.0f}%", ha="center", va="center", fontsize=8 if k > 3 else 9.5,
                        color="white" if cmn[i, j] > 0.55 else INK)
        names = ["Negative", "Positive"] if k == 2 else [f"Class {c + 1}" for c in range(k)]
        ax.set_xticks(range(k)); ax.set_xticklabels(names, fontsize=8.5, rotation=0 if k <= 3 else 45)
        ax.set_yticks(range(k)); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)
        save(fig, f"{OUT}/cm/fig_cm_{d}.png")

    # calibration curves (random forest, pooled test predictions), one file per binary dataset
    for d, v in X["calib"].items():
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 3)), label="Perfect calibration")
        for tag, c, nm in [("ALLF", GRAY, "All features"), ("HYMS", BLUE, "HyMS-PSO subset")]:
            ax.plot(v[tag]["fx"], v[tag]["fy"], "o-", color=c, lw=1.8, ms=6, mec="white", mew=1,
                    label=f"{nm} (Brier {v[tag]['brier']:.3f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraction of positives")
        ax.legend(loc="upper left", fontsize=8)
        save(fig, f"{OUT}/calib/fig_calib_{d}.png")
    print("extra done")

# ====================================================================== robustness
if "rob" in parts and glob.glob("/home/claude/exp/results_rob/*.pkl"):
    R = []
    for p in glob.glob("/home/claude/exp/results_rob/*.pkl"):
        r = pickle.load(open(p, "rb"))
        for m, v in r["fs"].items():
            R.append(dict(ds=r["ds"], cond=r["cond"], lvl=r["lvl"], run=r["run"], method=m,
                          bacc=100 * np.mean([v["eval"][c]["BAcc"] for c in v["eval"]]), nsel=v["nsel"]))
    # clean level from the main runs (runs 1-5)
    for d in ["UHD", "HF", "SPT", "SPTF", "STL"]:
        for run in range(1, 6):
            res = pickle.load(open(f"/home/claude/exp/results_v2/{d}_r{run}.pkl", "rb"))
            for m in ["MT1", "MT6", "MT8", "HYMS"]:
                v = res["fs"][m]
                for cond in ["miss", "imb", "noise"]:
                    R.append(dict(ds=d, cond=cond, lvl=0.0 if cond != "imb" else 1.0, run=run, method=m,
                                  bacc=100 * np.mean([v["eval"][c]["BAcc"] for c in ["SVM", "KNN", "DT", "RF"]]), nsel=v["nsel"]))
            for cond in ["miss", "imb", "noise"]:
                R.append(dict(ds=d, cond=cond, lvl=0.0 if cond != "imb" else 1.0, run=run, method="ALLF",
                              bacc=100 * np.mean([res["base"][c]["BAcc"] for c in ["SVM", "KNN", "DT", "RF"]]), nsel=res["D"]))
    R = pd.DataFrame(R)
    pickle.dump(R, open("/home/claude/exp/rob_long.pkl", "wb"))
    ML = {"HYMS": "HyMS-PSO", "MT1": "BPSO", "MT6": "GA", "MT8": "ABC", "ALLF": "All features"}
    MC = {"HYMS": BLUE, "MT1": CAT[1], "MT6": CAT[6], "MT8": CAT[3], "ALLF": GRAY}
    XL = {"miss": ("Share of missing values injected (%)", lambda l: 100 * l),
          "imb": ("Share of the positive training class kept (%)", lambda l: 100 * l),
          "noise": ("Share of training labels flipped (%)", lambda l: 100 * l)}
    for cond in ["miss", "imb", "noise"]:
        x = R[R.cond == cond]
        g = x.groupby(["method", "lvl"]).bacc.agg(["mean", "sem"]).reset_index()
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        for m in ["ALLF", "MT1", "MT6", "MT8", "HYMS"]:
            gg = g[g.method == m].sort_values("lvl")
            xs = XL[cond][1](gg.lvl.values)
            ax.plot(xs, gg["mean"], "o-", color=MC[m], lw=2.6 if m == "HYMS" else 1.6, ms=7 if m == "HYMS" else 5,
                    label=ML[m], zorder=4 if m == "HYMS" else 2, mec="white", mew=1)
            ax.fill_between(xs, gg["mean"] - gg["sem"], gg["mean"] + gg["sem"], color=MC[m], alpha=0.12 if m == "HYMS" else 0.05, lw=0)
        ax.set_xticks(sorted(XL[cond][1](g.lvl.unique())))
        if cond == "imb":
            ax.invert_xaxis()
        ax.set_xlabel(XL[cond][0]); ax.set_ylabel("Mean test balanced accuracy (%)")
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=8, handlelength=1.5, columnspacing=1)
        save(fig, f"{OUT}/main/fig_rob_{cond}.png")
    print("rob done")

# ====================================================================== scalability
if "scal" in parts and glob.glob("/home/claude/exp/results_scal/*.pkl"):
    R = []
    for p in glob.glob("/home/claude/exp/results_scal/*.pkl"):
        r = pickle.load(open(p, "rb"))
        for m, v in r["fs"].items():
            R.append(dict(D=r["D"], run=r["run"], method=m, **v))
    R = pd.DataFrame(R)
    pickle.dump(R, open("/home/claude/exp/scal_long.pkl", "wb"))
    ML = {"HYMS": "HyMS-PSO", "MT1": "BPSO", "MT6": "GA", "MT8": "ABC"}
    MC = {"HYMS": BLUE, "MT1": CAT[1], "MT6": CAT[6], "MT8": CAT[3]}
    for key, ylab, logy, fn in [("time", "Search time per run (s, log scale)", True, "fig_scal_time.png"),
                                ("peak_mb", "Peak memory of the search (MB, log scale)", True, "fig_scal_mem.png"),
                                ("recall", "Informative features recovered (%)", False, "fig_scal_recall.png"),
                                ("prec", "Share of selected features that are informative (%)", False, "fig_scal_prec.png"),
                                ("bacc", "Mean test balanced accuracy (%)", False, "fig_scal_bacc.png"),
                                ("nsel", "Number of selected features (log scale)", True, "fig_scal_nsel.png")]:
        g = R.groupby(["method", "D"])[key].mean().reset_index()
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        for m in ["MT1", "MT6", "MT8", "HYMS"]:
            gg = g[g.method == m].sort_values("D")
            yv = gg[key] * (100 if key in ("recall", "prec", "bacc") else 1)
            ax.plot(gg.D, yv, "o-", color=MC[m], lw=2.6 if m == "HYMS" else 1.6, ms=7 if m == "HYMS" else 5,
                    label=ML[m], zorder=4 if m == "HYMS" else 2, mec="white", mew=1)
        ax.set_xscale("log"); ax.set_xticks(sorted(R.D.unique())); ax.set_xticklabels([f"{v:,}" for v in sorted(R.D.unique())])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Number of features D (log scale)"); ax.set_ylabel(ylab)
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8.5)
        save(fig, f"{OUT}/main/{fn}")
    print("scal done")
