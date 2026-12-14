"""Supplementary Material: detailed results of HyMS-PSO -> content_supp.json (S-numbered)."""
import json
from res_common import *

doc = Doc(prefix="S")


# ============================================================================== intro
doc.h1("Supplementary Material: Detailed Results of HyMS-PSO")
doc.p("This supplement gives the detailed results behind Section 4 of the main text. Section S1 shows the class "
      "distributions. Sections S2 and S3 report the development set (six cardiac datasets) and the confirmation set "
      "(eleven benchmark datasets) separately, with per-dataset and per-classifier values and all statistical tests. "
      "Sections S4 to S7 give the results on high-dimensional data, the per-dataset ablation results, the search times "
      "and the SHAP plots for all cardiac datasets. The protocol is the one of Section 3: ten stratified 70/30 splits, "
      "pre-processing fitted on the training part, the same fitness and a budget of 4,040 fitness evaluations for every "
      "wrapper. Balanced accuracy (BAcc) is the primary test metric. Paired comparisons use 40 values per dataset (ten "
      "runs × four classifiers).")
doc.h2("S1 Class distributions")
doc.fig_id("donut_dev"); doc.fig_id("donut_conf")
doc.p(f"{doc.F('donut_dev')} and {doc.F('donut_conf')} show the class distributions. In the development set, "
      f"{lst([AB(d) for d in VD.DS if VD.dsum.loc[d, 'ir'] > 1.5])} are clearly imbalanced, with imbalance ratios of "
      + lst([f"{VD.dsum.loc[d, 'ir']:.1f}" for d in VD.DS if VD.dsum.loc[d, 'ir'] > 1.5])
      + f". In the confirmation set, the ratio ranges from {VC.dsum.ir.min():.1f} to {VC.dsum.ir.max():.1f}, and "
      f"{lst([AB(d) for d in VC.DS if VC.dsum.loc[d, 'C'] > 2])} have more than two classes. On such data, plain "
      f"accuracy can hide a weak minority class, which is why BAcc is used as the main metric.")
doc.figure("donut_dev", f"{FIG}/dev/fig_class_donut.png", "Class distribution of the development datasets (one ring per "
           "dataset; the outer ring is the first dataset listed in Section 3.1). Orange is the positive or minority class.", 4.6)
doc.figure("donut_conf", f"{FIG}/conf/fig_class_donut.png", "Class distribution of the confirmation datasets (one ring "
           "per dataset). For multi-class datasets, each colour is one class.", 4.6)


# ============================================================================== per-set block
def set_block(V, S, FO, tag, sec, title, full_tables):
    DS = V.DS
    sub = f"{FIG}/{tag}"
    doc.h2(f"{sec} {title}")

    # ---------------------------------------------------------------- search quality
    doc.h3(f"{sec}.1 Search quality")
    frs = S["fr_fit_s"]
    fwin = [d for d in DS if V.fit.loc[d, P_] >= V.fit.loc[d].max() - 1e-9]
    doc.p(f"The fitness of Eq. (2) is the quantity that every optimiser maximises. {doc.T(f'fit_{tag}')} reports the mean "
          f"best fitness over the ten runs. For HyMS-PSO, the value is taken before the elite re-scoring step (C5), "
          f"because C5 may replace the best subset by one with a slightly lower fitness on the search partition. This "
          f"keeps the comparison of search quality fair. The effect of C5 is examined in Section 4.5 of the main text.")
    rows = []
    for d in DS:
        mx = V.fit.loc[d].max()
        rows.append([AB(d)] + [dict(t=ms(V.fit.loc[d, m], V.fit_sd.loc[d, m], 4), b=bool(abs(V.fit.loc[d, m] - mx) < 1e-9)) for m in MT])
    doc.table(f"fit_{tag}", f"Mean best fitness over ten runs ({title.lower()}; higher is better).",
              [["Dataset"] + [hdr(m) for m in MT]], rows, [9] + [9.1] * len(MT), font=12,
              note="Bold marks the highest mean in each row. Fitness of HyMS-PSO is measured before elite re-scoring.")
    ft = S["ftests_s"]
    npos = int(((ft.p_w < 0.05) & (ft["diff"] > 0)).sum()); nneg = int(((ft.p_w < 0.05) & (ft["diff"] < 0)).sum())
    big = sorted(DS, key=lambda d: -V.D[d])[:3]
    doc.p(f"HyMS-PSO reaches the highest mean fitness on {num(len(fwin))} of the {num(len(DS))} datasets "
          f"({lst([AB(d) for d in fwin])}). "
          f"On the three largest feature spaces, the mean fitness of HyMS-PSO and of the strongest competitor is "
          + lst([f"{V.fit.loc[d, P_]:.4f} against {V.fit.loc[d, COMP].max():.4f} ({lbl(V.fit.loc[d, COMP].idxmax())}) "
                 f"on {AB(d)} (D = {V.D[d]:,})" for d in big]) + ". "
          f"Over the {len(ft)} paired comparisons (Wilcoxon test over ten runs), HyMS-PSO has a significantly higher "
          f"fitness in {npos} and a significantly lower fitness in {nneg}. The Friedman test over the {frs['N']} "
          f"dataset–run blocks gives χ² = {frs['chi2']:.2f} ({pfmt(frs['p'])}). HyMS-PSO ranks {ordinal(rank_of(frs['ranks']))} "
          f"of {len(MT)} with a mean rank of {frs['ranks'][P_]:.2f} ({doc.F(f'rankfit_{tag}')}).")
    tied = [d for d in DS if V.fit.loc[d].max() - V.fit.loc[d].min() < 0.002]
    if tied:
        doc.p(f"On {lst([AB(d) for d in tied])}, all methods are within 0.002 of each other. "
              + ("These feature spaces are small, and most methods reach" if len(tied) > 1 else
                 "This feature space is small, and most methods reach") + " the same or nearly the same best subset.")
    doc.figure(f"rankfit_{tag}", f"{sub}/fig_rank_fit.png", f"Mean Friedman rank on best fitness, {title.lower()} "
               "(lower is better). HyMS-PSO is shown in blue.", 5.0)
    conv_ds = [d for d in (DS if tag == "dev" else ["COLON", "LEUK", "PROS"]) if d in DS]
    for d in conv_ds:
        doc.fig_id(f"conv_{d}")
    conv = S["conv"]
    fin = {d: {m: conv[d][m][-1] for m in MT} for d in conv_ds}
    reach = {d: (int(np.argmax(conv[d][P_] >= conv[d][P_][-1] - 1e-3)) + 1) * 40 + 40 for d in conv_ds}
    first_above = {}
    for d in conv_ds:
        best_o = max(fin[d][m] for m in COMP)
        k = np.argmax(conv[d][P_] >= best_o) if (conv[d][P_] >= best_o).any() else None
        first_above[d] = None if k is None else (k + 1) * 40 + 40
    doc.p(f"{doc.F(f'conv_{conv_ds[0]}')} to {doc.F(f'conv_{conv_ds[-1]}')} show the mean convergence curves"
          + (" on the three microarray datasets" if tag == "conf" else "") + ". The horizontal axis counts fitness "
          "evaluations, so all methods are compared at equal cost. "
          + " ".join([f"On {AB(d)}, HyMS-PSO ends at {fin[d][P_]:.3f} against {max(fin[d][m] for m in COMP):.3f} for the best "
                      f"competitor" + (f", and it passes the final value of every competitor after about {first_above[d]:,} "
                                       f"evaluations." if first_above[d] else ".")
                      for d in conv_ds if V.D[d] > 20])
          + (f" On {lst([AB(d) for d in conv_ds if V.D[d] <= 20])}, the curves meet within the first few hundred "
             f"evaluations and cannot be separated." if any(V.D[d] <= 20 for d in conv_ds) else ""))
    for d in conv_ds:
        doc.figure(f"conv_{d}", f"{sub}/fig_conv_{d}.png", f"Mean best fitness against fitness evaluations on {AB(d)} "
                   f"(ten runs). HyMS-PSO is the thick blue line.", 5.4)

    # ---------------------------------------------------------------- subset size
    doc.h3(f"{sec}.2 Size of the selected subsets")
    frn = S["fr_nsel"]
    rows = []
    for d in DS:
        mn = V.ns.loc[d].min()
        rows.append([f"{AB(d)}\n({V.D[d]:,})"] + [dict(t=ms(V.ns.loc[d, m], V.ns_sd.loc[d, m], 1), b=bool(abs(V.ns.loc[d, m] - mn) < 1e-9)) for m in MT])
    doc.p(f"{doc.T(f'nsel_{tag}')} gives the mean number of selected features, and {doc.F(f'feat_{tag}')} shows the "
          f"same values as a share of the original number of features.")
    doc.table(f"nsel_{tag}", f"Mean number of selected features ± standard deviation ({title.lower()}). The original "
              f"number of features is given in brackets.", [["Dataset"] + [hdr(m) for m in MT]], rows,
              [11] + [8.9] * len(MT), font=12, note="Bold marks the smallest mean subset in each row.")
    doc.figure(f"feat_{tag}", f"{sub}/fig_feat_heat.png", f"Share of features retained (% of the original set) by each "
               f"method on each dataset of the {title.lower()}.", 6.0)
    nwin = [d for d in DS if V.ns.loc[d, P_] <= V.ns.loc[d].min() + 1e-9]
    doc.p(f"HyMS-PSO keeps the smallest subsets on {num(len(nwin))} of the {num(len(DS))} datasets. Its reduction of "
          f"the feature set ranges from {V.red.min():.0f}% on {AB(V.red.idxmin())} to {V.red.max():.0f}% on "
          f"{AB(V.red.idxmax())}. "
          + " ".join([f"On {AB(d)}, it keeps {V.ns.loc[d, P_]:,.1f} of {V.D[d]:,} features, against "
                      f"{V.ns.loc[d, COMP].median():,.1f} for the median competitor and {V.ns.loc[d, COMP].min():,.1f} for the most compact "
                      f"competitor ({lbl(V.ns.loc[d, COMP].idxmin())})." for d in big])
          + f" The Friedman test on subset size (χ² = {frn['chi2']:.2f}, {pfmt(frn['p'])}) places HyMS-PSO "
          f"{ordinal(rank_of(frn['ranks']))} of {len(MT)} (mean rank {frn['ranks'][P_]:.2f}).")
    srk = V.ns.rank(axis=1)[P_]
    large = [d for d in DS if srk[d] >= 8]
    if large:
        doc.p(f"The pattern is different on {lst([AB(d) for d in large])}. Here HyMS-PSO keeps the largest or nearly the "
              f"largest subsets, although the gap is small: "
              + lst([f"{V.ns.loc[d, P_]:.1f} against {V.ns.loc[d, COMP].min():.1f} features on {AB(d)}" for d in large])
              + ". These datasets have few features, and many subsets of different sizes reach almost the same fitness. "
              "The size term of Eq. (2) has a weight of only 0.1, so it does not separate them strongly.")

    # ---------------------------------------------------------------- test performance
    doc.h3(f"{sec}.3 Test performance against the other wrappers")
    if full_tables:
        rows = []
        for d in DS:
            for c in CLFS:
                mx = V.bm.loc[(d, c)].max()
                rows.append([AB(d) if c == CLFS[0] else "", c] + [dict(t=ms(V.bm.loc[(d, c), m], V.bs.loc[(d, c), m]), b=bool(abs(V.bm.loc[(d, c), m] - mx) < 1e-9)) for m in MT])
        doc.table(f"bacc_{tag}", f"Mean test balanced accuracy (%) ± standard deviation over ten runs ({title.lower()}).",
                  [["Dataset", "Clf."] + [hdr(m) for m in MT]], rows, [7, 6] + [8.7] * len(MT), font=12,
                  note="Bold marks the highest mean in each row; ties are all marked.")
        ntop = int((V.bm.values >= V.bm.values.max(1, keepdims=True) - 1e-9)[:, MT.index(P_)].sum())
        nrow = V.bm.shape[0]
    else:
        rows = []
        for d in DS:
            mx = V.bds.loc[d].max()
            rows.append([AB(d)] + [dict(t=f"{V.bds.loc[d, m]:.2f}", b=bool(abs(V.bds.loc[d, m] - mx) < 1e-9)) for m in MT])
        rows.append([dict(t="Mean", i=True)] + [dict(t=f"{V.bds[m].mean():.2f}", i=True) for m in MT])
        doc.table(f"bacc_{tag}", f"Mean test balanced accuracy (%) over ten runs and four classifiers ({title.lower()}).",
                  [["Dataset"] + [hdr(m) for m in MT]], rows, [10] + [9] * len(MT), font=13,
                  note="Bold marks the highest mean in each row. Per-classifier values are shown in the heat map.")
        ntop = int((V.bm.values >= V.bm.values.max(1, keepdims=True) - 1e-9)[:, MT.index(P_)].sum())
        nrow = V.bm.shape[0]
    doc.p(f"{doc.T(f'bacc_{tag}')} reports the test balanced accuracy, and {doc.F(f'heat_{tag}')} shows every "
          f"dataset–classifier pair as a heat map. HyMS-PSO has the highest or joint-highest mean in {ntop} of the "
          f"{nrow} dataset–classifier pairs.")
    doc.figure(f"heat_{tag}", f"{sub}/fig_heat_BAcc.png", f"Mean test balanced accuracy (%) of each method (rows) for "
               f"each dataset–classifier pair (columns), {title.lower()}. White dots mark the best method in each column.", 6.6)
    bo = V.bds[COMP].max(1); bon = V.bds[COMP].idxmax(1)
    gap = V.bds[P_] - bo
    ahead = [d for d in DS if gap[d] > 0]
    doc.p((f"Averaged over the four classifiers, HyMS-PSO is ahead of every competitor on {num(len(ahead))} of the "
           f"{num(len(DS))} datasets ({lst([f'{AB(d)}, {sg(gap[d])} pp' for d in ahead])}). " if ahead else
           "Averaged over the four classifiers, HyMS-PSO is not ahead of every competitor on any dataset. ")
          + (f"It is behind the best competitor on {lst([f'{AB(d)} ({lbl(bon[d])}, {sg(gap[d])} pp)' for d in DS if gap[d] < 0])}. " if any(gap < 0) else "")
          + f"Its mean balanced accuracy over the {title.lower()} is {V.bds[P_].mean():.2f}%, against "
          f"{V.bds[COMP].mean().max():.2f}% for the best competitor on average "
          f"({lbl(V.bds[COMP].mean().idxmax())}). The differences between wrappers are small on most datasets, often "
          f"below one percentage point.")
    fa = S["fr_acc"]
    doc.p(f"The secondary metrics give a similar picture. The mean test accuracy of HyMS-PSO is {V.ads[P_].mean():.2f}% "
          f"against {V.ads[COMP].mean().max():.2f}% for the best competitor on average, and its mean MCC is "
          f"{V.mcc[P_].mean():.3f} against {V.mcc[COMP].mean().max():.3f}. In the Friedman test on accuracy, HyMS-PSO "
          f"ranks {ordinal(rank_of(fa['ranks']))} of {len(MT)} ({fa['ranks'][P_]:.2f}; {pfmt(fa['p'])}).")
    doc.figure(f"pareto_{tag}", f"{sub}/fig_pareto.png", f"Mean test balanced accuracy against the share of features "
               f"retained, {title.lower()} (log scale). Blue: HyMS-PSO; grey: MT1–MT8.", 5.6)
    srk = V.ns.rank(axis=1)[P_]
    edge = [d for d in DS if srk[d] <= 2]
    doc.p(f"{doc.F(f'pareto_{tag}')} combines accuracy and compactness. "
          + (f"On {'all' if len(edge) == len(DS) else num(len(edge)) + ' of the ' + num(len(DS))} datasets"
             + (f" ({lst([AB(d) for d in edge])})" if len(edge) < len(DS) else "")
             + ", HyMS-PSO lies at or next to the left edge of its cluster, which means the smallest or second-smallest "
             "subsets, while its vertical "
             "position is within the range of the other wrappers. " if edge else "")
          + ("On these datasets, the main benefit of HyMS-PSO is a smaller model at a similar balanced accuracy, rather "
             "than a higher balanced accuracy." if edge else
             "HyMS-PSO does not give the smallest subsets on this set."))

    # ---------------------------------------------------------------- statistics
    doc.h3(f"{sec}.4 Statistical validation")
    tests = S["tests"]
    nn, nt = shapiro_count(V)
    sig_b = tests[(tests.p_w_holm < 0.05) & (tests["diff"] > 0)]
    sig_w = tests[(tests.p_w_holm < 0.05) & (tests["diff"] < 0)]
    doc.p(f"The Shapiro–Wilk test rejected normality of the paired differences in {nn} of {nt} testable cases. The "
          f"Wilcoxon signed-rank test with Holm correction over the eight competitors is therefore the main test. "
          f"{doc.T(f'wil_{tag}')} gives the mean difference in balanced accuracy, the adjusted p-value, Cliff's δ and "
          f"the win/tie/loss counts of HyMS-PSO for each dataset and competitor.")
    rows = []
    for d in DS:
        row = [AB(d)]
        for m in COMP:
            t = tests[(tests.ds == d) & (tests.method == m)].iloc[0]
            row.append(dict(t=f"{sg(t['diff'])}\n{pv(t.p_w_holm)}\n{sg(t.delta)}\n{t.win}/{t.tie}/{t.loss}", b=bool(t.p_w_holm < 0.05)))
        rows.append(row)
    doc.table(f"wil_{tag}", f"Balanced accuracy of HyMS-PSO against each competitor ({title.lower()}). Each cell gives "
              "the mean difference (pp), the Holm-adjusted Wilcoxon p-value, Cliff's δ and win/tie/loss counts over 40 pairs.",
              [["Dataset"] + [hdr(m) for m in COMP]], rows, [10] + [10] * len(COMP), font=12,
              note="Bold marks adjusted p < 0.05. Positive differences and δ favour HyMS-PSO.")
    from stats_utils import holm
    t_sig = np.concatenate([np.array(holm(tests[tests.ds == d].p_t.fillna(1).values)) < 0.05 for d in DS])
    w_sig = np.concatenate([tests[tests.ds == d].p_w_holm.values < 0.05 for d in DS])
    agree = int((t_sig == w_sig).sum())
    small = int((tests.delta.abs() < 0.147).sum())
    doc.p((f"After correction, HyMS-PSO is significantly better than "
           f"{lst([f'{lbl(r.method)} on {AB(r.ds)} ({sg(r.diff)} pp, δ = {sg(r.delta)})' for r in sig_b.itertuples()])}"
           if len(sig_b) else "After correction, HyMS-PSO is not significantly better than any competitor on any dataset")
          + (f", and significantly worse than {lst([f'{lbl(r.method)} on {AB(r.ds)} ({sg(r.diff)} pp, δ = {sg(r.delta)})' for r in sig_w.itertuples()])}. "
             if len(sig_w) else ". It is not significantly worse than any competitor on any dataset. ")
          + f"The paired t-test with the same correction agrees with the Wilcoxon test in {agree} of the {len(tests)} "
          f"comparisons. Cliff's δ is negligible (|δ| < 0.147) in {small} of the {len(tests)} comparisons. "
          f"{doc.F(f'pval_{tag}')} maps the signed adjusted p-values.")
    doc.figure(f"pval_{tag}", f"{sub}/fig_pval_heat.png", f"Signed −log10 of the Holm-adjusted Wilcoxon p-values, "
               f"{title.lower()}. Blue favours HyMS-PSO and red favours the competitor. Cell labels give the mean "
               f"difference in balanced accuracy (pp); * marks p < 0.05.", 6.0)
    fr = S["fr_bacc"]
    rk = fr["ranks"]
    best_m = min(rk, key=rk.get)
    within = [m for m in MT if abs(rk[m] - rk[P_]) < fr["cd"] and m != P_]
    doc.p(f"The Friedman test across all {len(MT)} wrappers, with the {fr['N']} dataset–classifier pairs as blocks, "
          f"gives χ² = {fr['chi2']:.2f} ({pfmt(fr['p'])}; Iman–Davenport F = {fr['ff']:.2f}, {pfmt(fr['p_ff'])}). "
          f"HyMS-PSO has a mean rank of {rk[P_]:.2f} and is placed {ordinal(rank_of(rk))} "
          f"({doc.F(f'rankb_{tag}')})"
          + (f"; the best mean rank belongs to {lbl(best_m)} ({rk[best_m]:.2f})" if best_m != P_ else "")
          + f". The Nemenyi critical difference is {fr['cd']:.2f} ({doc.F(f'cd_{tag}')}). "
          + (f"All other methods lie within one critical difference of HyMS-PSO, so the ranking cannot separate it "
             f"from any of them." if len(within) == len(MT) - 1 else
             f"HyMS-PSO is separated from {lst([lbl(m) for m in MT if m != P_ and m not in within])}, which "
             f"{'rank' if len(MT) - 1 - len(within) > 1 else 'ranks'} "
             f"{'lower' if all(rk[m] > rk[P_] for m in MT if m != P_ and m not in within) else 'differently'}; it cannot be "
             f"separated from the remaining methods."))
    doc.figure(f"rankb_{tag}", f"{sub}/fig_rank_bacc.png", f"Mean Friedman rank on test balanced accuracy, "
               f"{title.lower()} (lower is better).", 5.0)
    doc.figure(f"cd_{tag}", f"{sub}/fig_cd.png", f"Critical difference diagram for test balanced accuracy, "
               f"{title.lower()} (Nemenyi, α = 0.05, CD = {fr['cd']:.2f}). Methods joined by a bar cannot be separated.", 6.4)
    W, T_, Lo = int(tests.win.sum()), int(tests.tie.sum()), int(tests.loss.sum()); TOT = W + T_ + Lo
    doc.p(f"Over all {TOT:,} paired comparisons, HyMS-PSO wins {W:,} ({100 * W / TOT:.1f}%), ties {T_:,} "
          f"({100 * T_ / TOT:.1f}%) and loses {Lo:,} ({100 * Lo / TOT:.1f}%) ({doc.F(f'wtl_{tag}')}). Ties occur when "
          f"two methods select the same subset, which is common on the small feature spaces.")
    doc.figure(f"wtl_{tag}", f"{sub}/fig_wtl.png", f"Win, tie and loss share of HyMS-PSO over all paired balanced-accuracy "
               f"comparisons, {title.lower()}.", 4.2)
    if tag == "dev":
        gb = {m: (V.F[V.F.method == P_].sort_values(["ds", "clf", "run"]).BAcc.values -
                  V.F[V.F.method == m].sort_values(["ds", "clf", "run"]).BAcc.values) for m in COMP}
        lo_m, hi_m = min(gb, key=lambda m: np.mean(gb[m])), max(gb, key=lambda m: np.mean(gb[m]))
        doc.p(f"{doc.F('gain_dev')} shows the spread of the differences. The mean difference ranges from "
              f"{sg(np.mean(gb[lo_m]))} pp against {lbl(lo_m)} to {sg(np.mean(gb[hi_m]))} pp against {lbl(hi_m)}. The "
              f"boxes are wide and centred near zero: the split-to-split variation is larger than the differences "
              f"between the methods.")
        doc.figure("gain_dev", f"{sub}/fig_gain_box.png", "Distribution of the balanced-accuracy difference (HyMS-PSO "
                   "minus competitor) over datasets, classifiers and runs of the development set. Diamonds are means.", 6.2)

    # ---------------------------------------------------------------- all-feature models and filters
    doc.h3(f"{sec}.5 Comparison with all-feature models and non-evolutionary selectors")
    va = S["vs_af"]
    gain = va[va.m > va.af]; sgg = va[(va.m > va.af) & (va.p < 0.05)]; sgl = va[(va.m < va.af) & (va.p < 0.05)]
    if full_tables:
        rows = []
        for r in va.itertuples():
            rows.append([AB(r.ds) if r.clf == CLFS[0] else "", r.clf, f"{V.ns.loc[r.ds, P_]:.1f} / {V.D[r.ds]}",
                         f"{r.af:.2f}", dict(t=f"{r.m:.2f}", b=bool(r.m > r.af)), sg(r.m - r.af), f"{r.af_auc:.2f}",
                         f"{r.m_auc:.2f}", f"{r.af_mcc:.3f}", f"{r.m_mcc:.3f}", pv(r.p), sg(r.delta)])
        doc.table(f"vsaf_{tag}", "HyMS-PSO subsets against all-feature models with the same classifier, development set "
                  "(mean of ten runs).", [["Dataset", "Clf.", "Features (HyMS / all)", "BAcc all (%)", "BAcc HyMS (%)",
                                           "Δ BAcc (pp)", "AUC all (%)", "AUC HyMS (%)", "MCC all", "MCC HyMS", "p",
                                           "Cliff's δ"]], rows, [7, 6, 10, 8, 8, 7, 8, 8, 7, 8, 7, 7], font=13,
                  note="Bold marks cases where the HyMS-PSO subset gives the higher mean balanced accuracy. p is the "
                       "Wilcoxon signed-rank test over the ten paired runs.")
    else:
        g = va.groupby("ds")[["m", "af", "m_auc", "af_auc"]].mean().reindex(DS)
        rows = [[AB(d), f"{V.ns.loc[d, P_]:,.1f} / {V.D[d]:,}", f"{g.loc[d, 'af']:.2f}",
                 dict(t=f"{g.loc[d, 'm']:.2f}", b=bool(g.loc[d, 'm'] > g.loc[d, 'af'])), sg(g.loc[d, 'm'] - g.loc[d, 'af']),
                 f"{g.loc[d, 'af_auc']:.2f}", f"{g.loc[d, 'm_auc']:.2f}",
                 f"{int(((va.ds == d) & (va.p < 0.05) & (va.m > va.af)).sum())} / {int(((va.ds == d) & (va.p < 0.05) & (va.m < va.af)).sum())}"]
                for d in DS]
        doc.table(f"vsaf_{tag}", "HyMS-PSO subsets against the same classifiers on all features, confirmation set (mean "
                  "over ten runs and four classifiers).", [["Dataset", "Features (HyMS / all)", "BAcc all (%)",
                                                            "BAcc HyMS (%)", "Δ BAcc (pp)", "AUC all (%)", "AUC HyMS (%)",
                                                            "Sig. gains / losses"]], rows,
                  [12, 15, 11, 11, 10, 11, 11, 13], font=14,
                  note="Bold marks a higher mean with the HyMS-PSO subset. The last column counts classifiers with a "
                       "significant Wilcoxon difference (p < 0.05) in favour of or against the subset.")
    doc.p(f"{doc.T(f'vsaf_{tag}')} compares each classifier trained on the HyMS-PSO subset with the same classifier "
          f"trained on all features, on the same splits. The subset gives a higher mean balanced accuracy in "
          f"{len(gain)} of {len(va)} dataset–classifier cases. The gain is significant in {len(sgg)} {'case' if len(sgg) == 1 else 'cases'}"
          + (f" ({lst([f'{AB(r.ds)} with {r.clf}, {sg(r.m - r.af)} pp' for r in sgg.itertuples()])})" if 0 < len(sgg) <= 6 else "")
          + f", and the loss is significant in {len(sgl)} {'case' if len(sgl) == 1 else 'cases'}"
          + (f" ({lst([f'{AB(r.ds)} with {r.clf}, {sg(r.m - r.af)} pp' for r in sgl.itertuples()])})" if 0 < len(sgl) <= 6 else "")
          + f". Averaged over all cases, the change is {sg((va.m - va.af).mean())} pp in balanced accuracy and "
          f"{sg((va.m_auc - va.af_auc).mean())} pp in AUC, with {V.red.mean():.0f}% fewer features on average.")
    by_clf = (va.m - va.af).groupby(va.clf).mean()
    doc.p(f"The effect depends on the classifier. The mean change is "
          + ", ".join([f"{sg(by_clf[c])} pp for {c}" for c in CLFS])
          + ". " + (f"The subset helps {lst([c for c in CLFS if by_clf[c] > 0])} on average and lowers the balanced "
                    f"accuracy of {lst([c for c in CLFS if by_clf[c] <= 0])}. " if any(by_clf > 0) else
                    "The subset lowers the mean balanced accuracy of every classifier. ")
          + ("KNN weighs every input equally in its distance, so irrelevant inputs harm it most, while a random forest "
             "chooses features inside each tree and gains little from an external selection."
             if by_clf["KNN"] > 0 and by_clf["RF"] < 0 else ""))
    af = S["af"]
    best_af = {d: af[af.ds == d].sort_values("BAcc").iloc[-1] for d in DS}
    prof = {p["ds"]: p for p in S["profile"]}
    beat = [d for d in DS if prof[d]["BAcc"][0] > best_af[d].BAcc]
    short = {d: best_af[d].BAcc - prof[d]["BAcc"][0] for d in DS}
    doc.p(f"A stricter reference is the best of the eight all-feature models on each dataset (LR, NB, KNN, SVM, DT, RF, "
          f"XGBoost and MLP), chosen with knowledge of the test results. HyMS-PSO with its best classifier "
          + (f"matches or exceeds it on {lst([AB(d) for d in beat])}" if beat else "does not exceed it on any dataset")
          + f". The largest shortfall is {max(short.values()):.2f} pp on {AB(max(short, key=short.get))} "
          f"({best_af[max(short, key=short.get)].clf}). {doc.F(f'vsaf_{tag}')} shows these comparisons.")
    doc.figure(f"vsaf_{tag}", f"{sub}/fig_vs_af.png", f"Mean test balanced accuracy of HyMS-PSO with its best classifier, "
               f"the same classifier on all features and the best all-feature model, {title.lower()}. Labels give the "
               f"classifier of HyMS-PSO and of the best all-feature model.", 6.4)
    fl = S["filt"]
    fm = {m: fl[fl.method == m].set_index("ds").BAcc.reindex(DS) for m in ["MI-Filter", "LASSO", "RFE-RF"]}
    fn_ = {m: fl[fl.method == m].set_index("ds").nsel.reindex(DS) for m in ["MI-Filter", "LASSO", "RFE-RF"]}
    rows = [[AB(d)] + [f"{fm[m][d]:.2f} ({fn_[m][d]:.1f})" for m in ["MI-Filter", "LASSO", "RFE-RF"]]
            + [f"{V.bds.loc[d, P_]:.2f} ({V.ns.loc[d, P_]:.1f})"] for d in DS]
    doc.table(f"filt_{tag}", f"Mean test balanced accuracy (%) over four classifiers, with the mean subset size in brackets, "
              f"for three non-evolutionary selectors and HyMS-PSO ({title.lower()}).",
              [["Dataset", "MI filter", "LASSO", "RFE-RF", "HyMS-PSO"]], rows, [16, 21, 21, 21, 21], font=15,
              note="The MI filter and RFE-RF keep the same number of features as HyMS-PSO in each run.")
    w_mi = int((V.bds[P_] > fm["MI-Filter"]).sum()); w_rfe = int((V.bds[P_] > fm["RFE-RF"]).sum())
    w_l = int((V.bds[P_] > fm["LASSO"]).sum())
    doc.p(f"{doc.T(f'filt_{tag}')} compares HyMS-PSO with three selectors that do not use a population search. At the "
          f"same subset size, HyMS-PSO is more accurate than the mutual-information filter on {num(w_mi)} of the "
          f"{num(len(DS))} datasets and more accurate than RFE with a random forest on {num(w_rfe)}. LASSO chooses its "
          f"own subset size. "
          + (f"It is at least as accurate as HyMS-PSO on every dataset. " if w_l == 0 else
             f"HyMS-PSO is more accurate than LASSO on {num(w_l)} {'dataset' if w_l == 1 else 'datasets'}. ")
          + (lambda lr: f"LASSO keeps more features than HyMS-PSO on {num(int((lr > 1).sum()))} datasets "
                        f"({(lr[lr > 1]).median():.1f} times as many in the median case)"
                        + (f", but far fewer on {lst([AB(d) for d in DS if lr[d] < 0.5])}" if (lr < 0.5).any() else "")
                        + ".")(fn_['LASSO'] / V.ns[P_]))
    return dict(fwin=fwin, ahead=ahead, gap=gap, sig_b=sig_b, sig_w=sig_w, W=W, T=T_, Lo=Lo, va=va)


RD = set_block(VD, SD, FD, "dev", "S2", "Development set", True)

# ---------------------------------------------------------------- profile + ROC (dev)
doc.h3("S2.6 Detailed performance of HyMS-PSO on the cardiac datasets")
prof = SD["profile"]
P = {p["ds"]: p for p in prof}
rows = [[AB(p["ds"]), p["clf"]] + [ms(*p[k], 2) if k not in ("MCC", "Kappa") else ms(*p[k], 3)
                                   for k in ["Acc", "Prec", "Rec", "Spec", "F1", "AUC", "MCC", "Kappa", "BAcc"]] for p in prof]
doc.p(f"{doc.T('profile')} gives the full metric profile of HyMS-PSO with the classifier that has the highest balanced "
      f"accuracy on each cardiac dataset.")
doc.table("profile", "Performance of HyMS-PSO with its best classifier on the development set (mean ± standard deviation, ten runs).",
          [["Dataset", "Classifier", "Accuracy (%)", "Precision (%)", "Sensitivity (%)", "Specificity (%)", "F1 (%)",
            "AUC (%)", "MCC", "Kappa", "BAcc (%)"]], rows, [8, 8] + [9] * 9, font=13)
mx_m = max(P, key=lambda d: P[d]["MCC"][0]); mn_m = min(P, key=lambda d: P[d]["MCC"][0])
unb = {d: P[d]["Rec"][0] - P[d]["Spec"][0] for d in P}
worst = max(unb, key=lambda d: abs(unb[d]))
doc.p(f"MCC is highest on {AB(mx_m)} ({P[mx_m]['MCC'][0]:.3f}) and lowest on {AB(mn_m)} ({P[mn_m]['MCC'][0]:.3f}). "
      f"The gap between sensitivity and specificity is largest on {AB(worst)} (sensitivity {P[worst]['Rec'][0]:.1f}%, "
      f"specificity {P[worst]['Spec'][0]:.1f}%). "
      + " ".join([f"On {AB(d)}, sensitivity is {P[d]['Rec'][0]:.1f}% and specificity {P[d]['Spec'][0]:.1f}%."
                  for d in ["MI", "HF"] if d in P and d != worst])
      + " Because the fitness uses balanced accuracy, neither class is ignored. A clinical deployment would still need "
        "a decision threshold chosen for the costs of missed and false alarms.")
roc = FD["roc"]
doc.figure("roc", f"{FIG}/dev/fig_roc.png", "Mean ROC curves of HyMS-PSO with its best classifier on each cardiac dataset "
           "(ten runs).", 5.2)
ra, rb = FD["radar"]
doc.p(f"{doc.F('roc')} shows the mean ROC curves. The AUC ranges from {min(v[0] for v in roc.values()):.3f} on "
      f"{AB(min(roc, key=lambda d: roc[d][0]))} to {max(v[0] for v in roc.values()):.3f} on "
      f"{AB(max(roc, key=lambda d: roc[d][0]))}. {doc.F('radar')} compares seven metrics of the HyMS-PSO subsets with "
      f"those of the full feature set, averaged over datasets and the four classifiers. The two profiles are close: "
      f"balanced accuracy {ra['BAcc']:.2f}% against {rb['BAcc']:.2f}%, AUC {ra['AUC']:.2f}% against {rb['AUC']:.2f}%, "
      f"sensitivity {ra['Rec']:.2f}% against {rb['Rec']:.2f}% and specificity {ra['Spec']:.2f}% against {rb['Spec']:.2f}%.")
doc.figure("radar", f"{FIG}/dev/fig_radar.png", "Seven test metrics (mean over the six cardiac datasets and the four "
           "classifiers) for the HyMS-PSO subsets and the full feature set.", 4.8)

RC = set_block(VC, SC, FC, "conf", "S3", "Confirmation set", False)

# ============================================================================== 4.4 high-dimensional
doc.h2("S4 Behaviour on high-dimensional data")
HD = [d for d in VA.DS if VA.D[d] >= 100]
rows = []
for d in HD:
    V = VD if d in VD.DS else VC
    rows.append([AB(d), f"{V.D[d]:,}", f"{V.dsum.loc[d, 'n']}", f"{V.fit.loc[d, P_]:.4f}", f"{V.fit.loc[d, COMP].max():.4f}",
                 f"{V.ns.loc[d, P_]:,.1f}", f"{V.ns.loc[d, COMP].median():,.1f}", f"{V.bds.loc[d, P_]:.2f}",
                 f"{V.bds.loc[d, COMP].max():.2f}", f"{V.bds.loc[d, COMP].median():.2f}"])
doc.p(f"Several components of HyMS-PSO target large feature spaces. {doc.T('hd')} collects "
      f"the {num(len(HD))} datasets with at least 100 features.")
doc.table("hd", "HyMS-PSO on the datasets with at least 100 features: fitness, subset size and test balanced accuracy "
          "(mean of ten runs) against the competitors.",
          [["Dataset", "D", "n", "Fitness HyMS", "Fitness best other", "Size HyMS", "Size median other", "BAcc HyMS (%)",
            "BAcc best other (%)", "BAcc median other (%)"]], rows, [9, 8, 7, 10, 10, 9, 10, 10, 11, 11], font=14)
hdb = {d: (VD if d in VD.DS else VC) for d in HD}
fit_lead = [d for d in HD if hdb[d].fit.loc[d, P_] >= hdb[d].fit.loc[d, COMP].max()]
acc_lead = [d for d in HD if hdb[d].bds.loc[d, P_] >= hdb[d].bds.loc[d, COMP].max()]
above_med = [d for d in HD if hdb[d].bds.loc[d, P_] > hdb[d].bds.loc[d, COMP].median()]
doc.p(f"On these datasets, HyMS-PSO reaches the highest fitness on {num(len(fit_lead))} of {num(len(HD))}"
      + (f" (all except {lst([AB(d) for d in HD if d not in fit_lead])})" if 0 < len(HD) - len(fit_lead) < len(HD) else "")
      + f". Its subsets are, in the median, "
      f"{100 * np.median([hdb[d].ns.loc[d, P_] / hdb[d].ns.loc[d, COMP].median() for d in HD]):.0f}% of the size of "
      f"those of the other wrappers. Its balanced accuracy is the highest on {num(len(acc_lead))} "
      f"({lst([AB(d) for d in acc_lead])}) and above the median of the competitors on "
      f"{'all ' + num(len(HD)) if len(above_med) == len(HD) else num(len(above_med))}. "
      f"The gain in search quality is therefore large on high-dimensional data, but it converts into higher test "
      f"accuracy only on some of these datasets.")

# ============================================================================== 4.5 ablation
doc.h2("S5 Ablation study per dataset")
ABN = ["H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]
ABL_L = {"H1_no_RGI": "H1: without C1 (random start)", "H2_no_VTF": "H2: without C2 (sigmoid transfer)",
         "H3_no_MLS": "H3: without C3 (local search)", "H4_no_STR": "H4: without C4 (restart)",
         "H5_no_C5": "H5: without C5 (elite re-scoring)"}
A_all = pd.concat([SD["abl"], SC["abl"]])
k = lambda c: "C" + c[1]
sigrows = A_all[(A_all.cfg != "Full") & (A_all.p < 0.05)]
lo_ = [f"{k(r.cfg)} on {AB(r.ds)} ({sg(-r.d_bacc)} pp)" for r in sigrows.itertuples() if r.d_bacc > 0]
hi_ = [f"{k(r.cfg)} on {AB(r.ds)} ({sg(-r.d_bacc)} pp)" for r in sigrows.itertuples() if r.d_bacc < 0]
doc.p(f"The ablation summary over datasets is given in Table 5 of the main text. {doc.F('abl_dev')} and "
      f"{doc.F('abl_conf')} show the mean test balanced accuracy of the full method and of the five variants on each "
      f"dataset. Out of {len(A_all[A_all.cfg != 'Full'])} variant–dataset pairs, removing a component significantly "
      f"lowers balanced accuracy in {len(lo_)} " + ("case" if len(lo_) == 1 else "cases")
      + (f": {lst(lo_)}" if lo_ else "") + f". It significantly raises balanced accuracy in {len(hi_)} "
      + ("case" if len(hi_) == 1 else "cases") + (f": {lst(hi_)}" if hi_ else "")
      + ". These counts use the Wilcoxon test over 40 pairs without correction for multiple comparisons. On all other "
        "pairs the difference is not significant.")
doc.figure("abl_dev", f"{FIG}/dev/fig_ablation.png", "Mean test balanced accuracy (four classifiers) of the full "
           "HyMS-PSO and its ablated variants on the development set.", 6.4)
doc.figure("abl_conf", f"{FIG}/conf/fig_ablation.png", "Mean test balanced accuracy (four classifiers) of the full "
           "HyMS-PSO and its ablated variants on the confirmation set.", 6.6)

# ============================================================================== 4.6 cost
doc.h2("S6 Computational cost")
tim = pd.concat([VD.tim, VC.tim])
rows = [[AB(d)] + [f"{tim.loc[d, m]:.1f}" for m in MT] for d in tim.index]
rows.append([dict(t="Mean", i=True)] + [dict(t=f"{tim[m].mean():.1f}", i=True) for m in MT])
doc.table("time", "Mean search time per run (seconds; one CPU core). All methods use 4,040 fitness evaluations.",
          [["Dataset"] + [hdr(m) for m in MT]], rows, [10] + [9] * len(MT), font=13,
          note="Repeated subsets are read from a cache but still count towards the budget.")
ratio = (tim[P_] / tim[COMP].median(1))
doc.p(f"{doc.T('time')} reports the search time. Since all methods use the same number of fitness evaluations, the "
      f"differences come from the cost of each evaluation, which grows with the size of the evaluated subsets, and "
      f"from the overhead of each optimiser. HyMS-PSO is faster than the median of the other wrappers on "
      f"{int((ratio < 1).sum())} of the {len(ratio)} datasets (time ratio {ratio.min():.2f} to {ratio.max():.2f}, median "
      f"{ratio.median():.2f}). This is consistent with its smaller subsets, which make each k-NN evaluation cheaper. The longest HyMS-PSO "
      f"search takes {tim[P_].max():.0f} s on {AB(tim[P_].idxmax())}. {doc.F('time')} shows the share of the total "
      f"search time used by each method on the development set.")
doc.figure("time", f"{FIG}/dev/fig_time_donut.png", "Share of the total search time on the development set used by each "
           "method.", 4.6)

# ============================================================================== 4.7 SHAP
doc.h2("S7 SHAP explanations for all cardiac datasets")
SDS = [d for d in ["UHD", "HF", "MI", "SPT", "SPTF", "STL", "SAH"] if d in SH]
for d in SDS:
    doc.fig_id(f"shap_{d}")
doc.p(f"SHAP values were computed for a random forest trained on the HyMS-PSO subset of the run with the median test "
      f"balanced accuracy of the random forest. {doc.F(f'shap_{SDS[0]}')} to {doc.F(f'shap_{SDS[-1]}')} show the "
      f"summary plots for the six cardiac datasets and for {AB('SAH')}, the cardiac dataset of the confirmation set. "
      f"Each dot is a test record. Its horizontal position is the effect of the feature on the predicted probability of "
      f"the positive class, and its colour is the feature value.")
freq = dict(SD["freq"]); freq.update(SC["freq"])
for d in SDS:
    doc.figure(f"shap_{d}", f"{FIG}/shap/fig_shap_{d}.png",
               f"SHAP summary plot of the random forest on the HyMS-PSO subset of {AB(d)} (run {SH[d]['run']}).", 5.4)
    imp = SH[d]["hy"]["imp"]; top = list(imp.index[:3])
    sv, X, names = SH[d]["sv"], SH[d]["X"], SH[d]["names"]
    dirs = []
    for f in top:
        j = names.index(f)
        if np.std(X[:, j]) > 0 and np.std(sv[:, j]) > 0:
            r = np.corrcoef(X[:, j], sv[:, j])[0, 1]
            dirs.append(f"higher values of {f} {'raise' if r > 0 else 'lower'} the predicted risk (r = {sg(r)})")
    share = 100 * imp.iloc[:3].sum() / imp.sum()
    doc.p(f"On {AB(d)} ({doc.F(f'shap_{d}')}), the model uses {num(len(imp))} features. The most influential are "
          f"{lst([desc(d, f) for f in top])}. Together they carry {share:.0f}% of the total mean |SHAP|. "
          + (cap("; ".join(dirs)) + ". " if dirs else "")
          + (f"None of the top {num(SH[d]['k'])} features is" if SH[d]['overlap'] == 0 else
             f"All {num(SH[d]['k'])} of the top {num(SH[d]['k'])} features are" if SH[d]['overlap'] == SH[d]['k'] else
             f"{cap(num(SH[d]['overlap']))} of the top {num(SH[d]['k'])} features {'is' if SH[d]['overlap'] == 1 else 'are'}")
          + " also among the top features of a random forest trained on all features."
          + (" The follow-up time reflects how long a patient was observed. It is known only in hindsight and should "
             "not be used in a model that predicts at admission." if d == "HF" and "time" in top else ""))
rows = []
for d in SDS:
    imp = SH[d]["hy"]["imp"]; fq = freq[d]
    stable = list(fq[fq >= 0.8].index)
    rows.append([AB(d), "\n".join([f"{f} ({imp[f]:.3f}; {100 * fq[f]:.0f}%)" for f in imp.index[:5]]),
                 ", ".join(stable[:12]) + (" …" if len(stable) > 12 else "") if stable else "—",
                 f"{SH[d]['overlap']} / {SH[d]['k']}", f"{100 * SH[d]['hy']['bacc']:.1f} / {100 * SH[d]['af']['bacc']:.1f}"])
doc.table("shap", "Top-five SHAP features (mean |SHAP|; selection frequency over ten runs), features selected in at least "
          "80% of runs, overlap with the top features of the all-feature random forest, and balanced accuracy of the two "
          "explained models.", [["Dataset", "Top-five features", "Selected in ≥ 80% of runs", "Overlap",
                                 "BAcc subset / all (%)"]], rows, [9, 34, 33, 9, 15], font=14)
stab = {d: int((freq[d] >= 0.8).sum()) for d in SDS}
ov = {d: SH[d]["overlap"] for d in SDS}
doc.p(f"{doc.T('shap')} summarises the explanations and the stability of the selection. The number of features chosen in "
      f"at least 80% of the runs is " + lst([f"{stab[d]} on {AB(d)}" for d in SDS]) + ". "
      f"The overlap between the top features of the reduced and the full model ranges from {min(ov.values())} to "
      f"{max(ov.values())}. A low overlap does not mean that the reduced model is wrong. When features are correlated, "
      f"a full model spreads importance across them, while the reduced model keeps one representative of each group. "
      f"The leading features should be read as statistical associations in these benchmark data, not as causal "
      f"risk factors.")


# ============================================================================== S8 further analyses
import os as _os
F4 = "/home/claude/exp/figs4"
XT = pickle.load(open("/home/claude/exp/extra.pkl", "rb"))
AN = pickle.load(open("/home/claude/exp/anova.pkl", "rb"))
doc.h2("S8 Further analyses: ANOVA, robustness, scalability, confusion matrices and calibration")
doc.h3("S8.1 Two-way and per-dataset ANOVA")
tw = AN["twoway"]
NM = {"C(method)": "Method", "C(ds)": "Dataset", "C(clf)": "Classifier", "C(method):C(ds)": "Method × dataset", "Residual": "Residual"}
rows = [[NM[i], f"{r.sum_sq:,.1f}", f"{r.df:.0f}", "—" if np.isnan(r.F) else f"{r.F:.2f}",
         "—" if np.isnan(r['PR(>F)']) else pv(r['PR(>F)']), "—" if i == "Residual" else f"{r.eta_p:.3f}"] for i, r in tw.iterrows()]
doc.p(f"{doc.T('anova2')} and {doc.T('anova3')} give a two-way ANOVA on the run-level balanced accuracy (method, dataset, classifier and the "
      f"method × dataset interaction) and a one-way repeated-measures ANOVA on each dataset. In the run-level model, the "
      f"dataset explains most of the variance, which hides the smaller method effect; the repeated-measures ANOVA of "
      f"the main text removes this variance by blocking.")
per = AN["per_ds"]
rows2 = [[AB(r.ds), f"{r.F:.2f}", pv(r.p), f"{r.eta_p:.3f}"] for r in per.itertuples()]
doc.table("anova2", "Two-way ANOVA on run-level test balanced accuracy (%).",
          [["Source", "Sum of squares", "df", "F", "p", "Partial η²"]], rows, [26, 18, 12, 14, 14, 16], font=15)
doc.table("anova3", "One-way repeated-measures ANOVA of the nine wrappers on each dataset (blocks: run × classifier).",
          [["Dataset", "F(8, 312)", "p", "Partial η²"]], rows2, [25, 25, 25, 25], font=15)
doc.h3("S8.2 Robustness per dataset")
RB = pickle.load(open("/home/claude/exp/rob_long.pkl", "rb"))
g = RB.groupby(["ds", "cond", "lvl", "method"]).bacc.mean().unstack()
rows = []
CL = {"miss": "Missing", "imb": "Positives kept", "noise": "Label noise"}
for d in ["UHD", "HF", "SPT", "SPTF", "STL"]:
    first = True
    for cond in ["miss", "imb", "noise"]:
        for l in sorted(g.loc[(d, cond)].index, reverse=(cond == "imb")):
            if l in (0.0, 1.0):
                continue
            r_ = g.loc[(d, cond, l)]; mx = r_[["HYMS", "MT1", "MT6", "MT8"]].max()
            rows.append([AB(d) if first else "", f"{CL[cond]} {100 * l:.0f}%"]
                        + [dict(t=f"{r_[m]:.2f}", b=bool(m != "ALLF" and r_[m] >= mx - 1e-9)) for m in ["HYMS", "MT6", "MT8", "MT1", "ALLF"]])
            first = False
doc.p(f"{doc.T('robds')} gives the mean test balanced accuracy of each method under each injected defect on each "
      f"cardiac dataset (five runs, four classifiers).")
doc.table("robds", "Robustness per dataset: mean test balanced accuracy (%) under injected defects.",
          [["Dataset", "Defect", "HyMS-PSO", "GA", "ABC", "BPSO", "All features"]], rows, [12, 20, 14, 13, 13, 13, 15], font=14,
          note="Bold marks the best wrapper in each row.")
doc.h3("S8.3 Scalability: memory and recall")
doc.p(f"{doc.F('scalm')} and {doc.F('scalr')} complete the scalability test of the main text with the peak memory of "
      f"the search and the share of the 10 informative features that each wrapper finds.")
doc.figure("scalm", f"{F4}/main/fig_scal_mem.png", "Peak memory of the search against the number of features "
           "(synthetic data; mean of three runs).", 5.0)
doc.figure("scalr", f"{F4}/main/fig_scal_recall.png", "Share of the 10 informative features found against the number of "
           "features (synthetic data; mean of three runs).", 5.0)
doc.h3("S8.4 Confusion matrices")
doc.p("The following figures show the confusion matrices of HyMS-PSO with its best classifier on every dataset, pooled "
      "over the ten test parts. Each cell gives the count and the percentage of the true class.")
for d in VA.DS:
    doc.figure(f"cm_{d}", f"{F4}/cm/fig_cm_{d}.png", f"Confusion matrix of HyMS-PSO ({SA['bestclf'][d]}) on {AB(d)}, pooled "
               "over ten test parts.", 3.0 if d not in ("VEH", "DERM", "WINE") else 3.8)
doc.h3("S8.5 Calibration of the random forest")
doc.p("The following figures show the calibration curves of the random forest trained on the HyMS-PSO subset and on all "
      "features for every binary dataset (pooled test predictions of ten runs, eight quantile bins). The Brier score is "
      "given in the legend.")
for d in [d for d in VA.DS if d in XT["calib"]]:
    doc.figure(f"cal_{d}", f"{F4}/calib/fig_calib_{d}.png", f"Calibration curves of the random forest on {AB(d)}.", 3.8)

doc.save("/home/claude/exp/content_supp.json")
json.dump(dict(t=doc.tref, f=doc.fref), open("/home/claude/exp/supp_refs.json", "w"))
print("supp:", doc.tn, "tables,", doc.fn, "figures")
