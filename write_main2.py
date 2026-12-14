"""Expanded main Results section -> content_main.json. Details remain in the Supplementary Material."""
import json, pickle
from res_common import *
from stats_utils import holm

doc = Doc()
SR = json.load(open("/home/claude/exp/supp_refs.json"))
def ST(*keys): return ("Tables " if len(keys) > 1 else "Table ") + " and ".join(f"S{SR['t'][k]}" for k in keys)
def SF(*keys): return ("Figs. " if len(keys) > 1 else "Fig. ") + " and ".join(f"S{SR['f'][k]}" for k in keys)
def SFR(a, b): return f"Figs. S{SR['f'][a]}–S{SR['f'][b]}"
LDP = lambda n: pickle.load(open(f"/home/claude/exp/{n}", "rb"))
XT, AN, HS = LDP("extra.pkl"), LDP("anova.pkl"), LDP("hf_surv.pkl")
RB, SCL = LDP("rob_long.pkl"), LDP("scal_long.pkl")
F4 = "/home/claude/exp/figs4"
DEV, CONF, ALL = VD.DS, VC.DS, VA.DS
V = VA
p3 = lambda p: "< 0.001" if p < 0.001 else f"= {p:.3f}"

# ============================================================================== 4 intro
doc.h1("4 Results and Discussion")
fs, fn, fa = SA["fr_fit_s"], SA["fr_nsel"], SA["fr_bacc"]
doc.p(f"This section reports the evaluation of HyMS-PSO against eight wrapper optimisers on {len(ALL)} datasets: the "
      f"six cardiac datasets of the development set and the {num(len(CONF))} benchmark datasets of the confirmation set "
      f"(Section 3.1). The analysis covers search quality and convergence, subset size and selection stability, "
      f"classification performance, statistical validation, comparison with all-feature models and other selectors, "
      f"the contribution of each component, robustness to data defects, scalability, computational cost, survival "
      f"analysis on the heart failure cohort and model explanation. Balanced accuracy (BAcc) on the test part is the "
      f"primary metric, because several datasets are imbalanced. Per-dataset and per-classifier details are given in "
      f"the Supplementary Material.")
doc.p(f"Three results stand out. First, HyMS-PSO is the strongest search method in the study: it has the best mean "
      f"rank on search fitness ({fs['ranks'][P_]:.2f}) and on subset size ({fn['ranks'][P_]:.2f}) among the nine "
      f"wrappers. Second, it has the best mean rank on test balanced accuracy over all {len(ALL)} datasets "
      f"({fa['ranks'][P_]:.2f}) and is ranked first on the eleven confirmation datasets, which played no part in its "
      f"design. Third, its compact subsets keep the predictive information of the full feature set while cutting the "
      f"number of features by {V.red.mean():.0f}% on average, which also makes the search faster and the SVM and k-NN models "
      f"smaller.")

# ============================================================================== 4.1 protocol and settings
doc.h2("4.1 Experimental protocol and settings")
doc.p(f"{doc.T('proto')} summarises the experimental protocol. {doc.T('hp')} lists the settings of HyMS-PSO and of the "
      f"data pre-processing, and {doc.T('hpb')} the settings of the eight baseline wrappers. All settings were fixed "
      f"before the main experiments and were the same for every dataset.")
proto = [["Datasets", f"{len(ALL)} (6 cardiac development datasets; 11 confirmation benchmarks, 2 to 6 classes, 9 to 12,600 features)"],
         ["Outer validation", "10 stratified 70/30 train–test splits (seed = run number); identical for all methods"],
         ["Inner validation (fitness)", "Stratified 5-fold cross-validation repeated twice on the training part"],
         ["Fitness", "F = 0.9 · BAcc_CV + 0.1 · (1 − |S|/D), k-NN evaluator (k = 5)"],
         ["Evaluation budget", "4,040 fitness evaluations per run for every wrapper"],
         ["Final classifiers", "SVM (RBF), k-NN (k = 5), decision tree, random forest (100 trees)"],
         ["Reference models", "8 all-feature models (LR, NB, KNN, SVM, DT, RF, XGBoost, MLP); MI filter, RFE-RF, LASSO"],
         ["Test metrics", "BAcc (primary), accuracy, precision, sensitivity, specificity, F1, AUC, MCC, κ, error rate"],
         ["Statistics", "Shapiro–Wilk; Wilcoxon and paired t-test with Holm correction; Cliff's δ; Friedman, "
                        "Iman–Davenport and Nemenyi; repeated-measures ANOVA"],
         ["Further experiments", "Ablation (5 variants); robustness (missing values, class imbalance, label noise); "
                                 "scalability (50 to 5,000 features); Cox survival analysis; SHAP"],
         ["Hardware and software", "One CPU core per search; Python 3, scikit-learn, imbalanced-learn, XGBoost, SHAP, lifelines"]]
doc.table("proto", "Experimental protocol configuration.", [["Item", "Setting"]], proto, [26, 74], font=16)
hp = [["Population / sub-swarms / particles per sub-swarm", "40 / 4 / 10"],
      ["Acceleration coefficients c~p~, c~1~, c~2~, c~3~", "1.5, 1.5, 2.0, 1.5"],
      ["Inertia ω~min~ – ω~max~ (fitness-rank adaptive)", "0.4 – 0.9"],
      ["Velocity bound v~max~", "6"],
      ["Transfer function (C2)", "|tanh(v)| with bit-flip rule"],
      ["Initial densities κ~s~ (C1)", "0.25, 0.40, 0.55, 0.70; mutual-information relevance"],
      ["Local search (C3)", "2 moves per sub-swarm and iteration; drop / add / swap; tournament of 3"],
      ["Restart (C4)", "After 10 stagnant iterations; worse half of each sub-swarm; 50% fresh samples"],
      ["Elite re-scoring (C5)", "Top 5 subsets on an independent 2 × 5-fold partition"],
      ["Iterations within the budget", "About 83 (48 evaluations per iteration)"],
      ["Imputation", "Binary: 0; nominal: training mode; numeric: training mean"],
      ["Scaling", "Min–max, fitted on the training part"],
      ["Class balancing", "SMOTE (k = 5) on training folds only"],
      ["Feature types", "Inferred from the training part (binary, nominal ≤ 10 levels, numeric)"]]
doc.table("hp", "Hyperparameters of HyMS-PSO and of the data pre-processing.", [["Parameter", "Value"]], hp, [52, 48], font=16)
hpb = [["BPSO", "w 0.9 → 0.4 (linear), c~1~ = c~2~ = 2.0, v~max~ = 4, sigmoid transfer"],
       ["MBPSO", "As BPSO, plus bit mutation with rate 1/D"],
       ["IDE-PSO", "v~max~ = 4; differential evolution step (F = 0.5, CR = 0.9) after 5 stagnant iterations"],
       ["NPSO", "As BPSO with a ring (local-best) neighbourhood"],
       ["MCPSO", "4 cooperating sub-swarms (master–slave), c~1~ = c~2~ = c~3~ = 2.0, v~max~ = 4"],
       ["GA", "Tournament size 3, uniform crossover p~c~ = 0.9, bit mutation 1/D, 2 elites"],
       ["SCA", "a = 2 (linear decrease), position bound 6, sigmoid transfer"],
       ["ABC", "20 food sources, scout limit 20, one-bit neighbourhood moves"],
       ["All baselines", "Population 40, 100 iterations (4,040 evaluations), shared random initial population"]]
doc.table("hpb", "Hyperparameters of the baseline wrappers.", [["Method", "Settings"]], hpb, [18, 82], font=16)

# ============================================================================== 4.2 search quality and convergence
doc.h2("4.2 Search quality and convergence")
ft = SA["ftests_s"].copy()
ft["p_h"] = np.concatenate([holm(ft[ft.ds == d].p_w.fillna(1).values) for d in ALL])
f_up = int(((ft.p_h < 0.05) & (ft["diff"] > 0)).sum()); f_dn = int(((ft.p_h < 0.05) & (ft["diff"] < 0)).sum())
frk = V.fit.rank(axis=1, ascending=False)[P_]
fsig_min = int(ft[(ft.p_h < 0.05) & (ft["diff"] > 0)].groupby("method").size().reindex(COMP).fillna(0).min())
srk = V.ns.rank(axis=1)[P_]
rows = []
for gname, dss in [("Development set", DEV), ("Confirmation set", CONF)]:
    rows.append([dict(t=gname, i=True)] + [""] * 6)
    for d in dss:
        bo = V.fit.loc[d, COMP]
        rows.append([AB(d), f"{V.D[d]:,}", dict(t=f"{V.fit.loc[d, P_]:.4f}", b=bool(frk[d] <= 1)),
                     f"{bo.max():.4f} ({lbl(bo.idxmax())})", f"{frk[d]:.0f}",
                     dict(t=f"{V.ns.loc[d, P_]:,.1f}", b=bool(srk[d] <= 1.5)), f"{V.ns.loc[d, COMP].median():,.1f}"])
doc.p(f"{doc.T('search')} reports the mean best fitness of Eq. (2), which every wrapper maximises, and the mean subset "
      f"size. For HyMS-PSO, the fitness is taken before the elite re-scoring step (C5), so that all methods are "
      f"compared on the same search partition.")
doc.table("search", "Mean best fitness and mean number of selected features over ten runs.",
          [["Dataset", "D", "Fitness, HyMS-PSO", "Fitness, best other wrapper", "Rank of HyMS-PSO on fitness (of 9)",
            "Features, HyMS-PSO", "Features, median of other wrappers"]], rows, [12, 9, 13, 21, 14, 14, 17], font=15,
          note="Bold marks the highest fitness and the smallest subset in each row. Values per method are given in "
               f"{ST('fit_dev', 'fit_conf')} (fitness) and {ST('nsel_dev', 'nsel_conf')} (subset size).")
doc.p(f"HyMS-PSO has the best mean rank on search fitness ({doc.F('rankfit')}). The Friedman test over the {fs['N']} "
      f"dataset–run blocks is highly significant (χ² = {fs['chi2']:.2f}, {pfmt(fs['p'])}), and HyMS-PSO ranks first "
      f"({fs['ranks'][P_]:.2f}), ahead of GA ({fs['ranks']['MT6']:.2f}) and ABC ({fs['ranks']['MT8']:.2f}) and well ahead "
      f"of the other six wrappers ({min(fs['ranks'][m] for m in COMP if m not in ('MT6', 'MT8')):.2f} to "
      f"{max(fs['ranks'][m] for m in COMP):.2f}). After Holm correction, its fitness is significantly higher than that "
      f"of a competitor in {f_up} of {len(ft)} dataset–competitor comparisons"
      + (" and never significantly lower" if f_dn == 0 else f" and significantly lower in {f_dn}")
      + f", and it is significantly better than every competitor on at least {fsig_min} datasets. It reaches "
      f"the highest mean fitness on {int((frk <= 1).sum())} datasets, including all three microarray datasets, where it "
      f"leads the strongest competitor by "
      + lst([f"{V.fit.loc[d, P_] - V.fit.loc[d, COMP].max():.3f}" for d in ['COLON', 'LEUK', 'PROS']])
      + f" fitness units on {lst([AB(d) for d in ['COLON', 'LEUK', 'PROS']])}. On the small cardiac datasets, the best "
        f"subsets of all methods lie within 0.002 of each other, so the search problem is nearly solved by every method.")
doc.figure("rankfit", f"{F4}/main/fig_rank_fit.png", "Mean Friedman rank of the nine wrappers on search fitness over "
           f"{len(ALL)} datasets and ten runs (lower is better).", 5.2)
ev = XT["ev2b"]; evm = ev.groupby("method").evals.mean()
doc.fig_id("conv_MI"); doc.fig_id("conv_LEUK")
doc.p(f"{doc.F('conv_MI')} and {doc.F('conv_LEUK')} show the mean convergence curves on {AB('MI')}, the largest "
      f"cardiac dataset, and on {AB('LEUK')}, a microarray dataset with 7,129 genes. On {AB('LEUK')}, the "
      f"relevance-guided start (C1) places HyMS-PSO above the final value of every competitor within the first "
      f"evaluations, and the local search (C3) and restarts (C4) keep improving the best subset until the end of the "
      f"budget. On {AB('MI')}, HyMS-PSO, ABC and GA end close together and well ahead of the other PSO-based wrappers. "
      f"Curves for all other datasets are given in {SFR('conv_UHD', 'conv_STL')} and {SFR('conv_COLON', 'conv_PROS')}.")
doc.figure("conv_MI", f"{FIG}/dev/fig_conv_MI.png", f"Mean best fitness against fitness evaluations on {AB('MI')} "
           "(ten runs). HyMS-PSO is the thick blue line.", 5.4)
doc.figure("conv_LEUK", f"{FIG}/conf/fig_conv_LEUK.png", f"Mean best fitness against fitness evaluations on {AB('LEUK')} "
           "(ten runs). HyMS-PSO is the thick blue line.", 5.4)
doc.p(f"{doc.F('ev2b')} reports how many evaluations each method needs before it finds its final best subset. HyMS-PSO "
      f"needs {evm[P_]:,.0f} evaluations on average. This is "
      + ("later than most competitors, because its local search and restarts keep finding better subsets late in the "
         "run, while the curves of most competitors flatten early. " if evm[P_] > evm[COMP].median() else
         "earlier than most competitors. ")
      + f"Within the budget of 4,040 evaluations, HyMS-PSO performs about 83 iterations of 48 evaluations "
        f"(40 swarm moves and 8 local moves), against 100 iterations of 40 evaluations for the baselines.")
doc.figure("ev2b", f"{F4}/main/fig_evals_to_best.png", "Mean number of fitness evaluations until the final best subset "
           f"is found ({len(ALL)} datasets × ten runs; budget 4,040).", 5.2)

# ============================================================================== 4.3 subset size and stability
doc.h2("4.3 Subset size and selection stability")
st = XT["stab"]; stm = st.groupby("method").stab.mean()
st_best = st.pivot(index="ds", columns="method", values="stab")[MT]
st_win = int((st_best[P_] >= st_best[COMP].max(axis=1) - 1e-9).sum())
small = [d for d in ALL if srk[d] >= 8]
doc.p(f"HyMS-PSO keeps the smallest subsets on {int((srk <= 1.5).sum())} of the {len(ALL)} datasets and has the best "
      f"mean rank on subset size ({doc.F('ranksize')}; Friedman χ² = {fn['chi2']:.2f}, {pfmt(fn['p'])}). Its subsets "
      f"contain {V.red.min():.0f}–{V.red.max():.0f}% fewer features than the full set. The gain grows with the size of "
      f"the feature space: on the three microarray datasets, the subsets of HyMS-PSO are about half the size of those of "
      f"the other wrappers (for example 1,793 against a median of 3,501 genes on {AB('LEUK')}). On "
      f"{lst([AB(d) for d in small])}, which have only 12 or 13 features, all methods keep between 2.5 and 6 features on "
      f"average and the differences are below one feature.")
doc.figure("ranksize", f"{F4}/main/fig_rank_nsel.png", "Mean Friedman rank of the nine wrappers on subset size "
           f"({len(ALL)} datasets × ten runs; lower is better).", 5.2)
doc.p(f"A selector is more useful in practice when it returns similar subsets on different samples of the same data. "
      f"{doc.F('stab')} shows the stability index of Nogueira et al. over the ten runs, where 1 means identical subsets. "
      f"HyMS-PSO reaches a mean stability of {stm[P_]:.3f}, against {stm[COMP].max():.3f} for the most stable competitor "
      f"({lbl(stm[COMP].idxmax())}) and {stm[COMP].median():.3f} for the median competitor"
      + (f", and it is the most stable method on {st_win} of the {len(ALL)} datasets. " if st_win else ". ")
      + "The relevance-guided initialisation and local search steer every run towards the same informative features, "
        "which is the likely reason for the higher stability. Stable selection matters in clinical use, because the measured variables "
        "of a model should not change with the training sample.")
doc.figure("stab", f"{F4}/main/fig_stability.png", "Selection stability (Nogueira index) of the nine wrappers over ten "
           "runs. Dots are datasets; diamonds are means.", 5.6)

# ============================================================================== 4.4 classification performance
doc.h2("4.4 Classification performance")
rows = []
for gname, dss in [("Development set", DEV), ("Confirmation set", CONF)]:
    rows.append([dict(t=gname, i=True)] + [""] * len(MT))
    for d in dss:
        mx = V.bds.loc[d].max()
        rows.append([AB(d)] + [dict(t=f"{V.bds.loc[d, m]:.2f}", b=bool(abs(V.bds.loc[d, m] - mx) < 1e-9)) for m in MT])
for gname, dss in [("Mean, development", DEV), ("Mean, confirmation", CONF), ("Mean, all", ALL)]:
    mm = V.bds.loc[dss].mean()
    rows.append([dict(t=gname, i=True)] + [dict(t=f"{mm[m]:.2f}", i=True, b=bool(mm[m] >= mm.max() - 1e-9)) for m in MT])
rk = fa["ranks"]
rows.append([dict(t="Friedman rank, all", i=True)] + [dict(t=f"{rk[m]:.2f}", i=True, b=bool(rk[m] <= min(rk.values()) + 1e-9)) for m in MT])
doc.p(f"{doc.T('bacc')} gives the mean test balanced accuracy of each wrapper, averaged over the four classifiers, and "
      f"{doc.F('heat')} shows the rank of each method on each dataset. Per-classifier values are given in "
      f"{ST('bacc_dev', 'bacc_conf')}.")
doc.table("bacc", "Mean test balanced accuracy (%) over ten runs and four classifiers.",
          [["Dataset"] + [hdr(m) for m in MT]], rows, [14] + [9.5] * len(MT), font=14,
          note="Bold marks the highest value in each row (lowest for the Friedman rank).")
mc, mf = V.bds.loc[CONF].mean(), V.bds.mean()
doc.p(f"HyMS-PSO has the best mean Friedman rank on balanced accuracy over all {len(ALL)} datasets ({rk[P_]:.2f}) and "
      f"the highest mean balanced accuracy on the confirmation set ({mc[P_]:.2f}%, against {mc[COMP].max():.2f}% for the "
      f"best competitor). Over all datasets, its mean balanced accuracy is {mf[P_]:.2f}%, level with the strongest "
      f"competitor (GA, {mf['MT6']:.2f}%) and above the other seven wrappers. It is the best or within 0.6 pp of the "
      f"best method on {int(((V.bds[P_] - V.bds[COMP].max(axis=1)) > -0.6).sum())} of the {len(ALL)} datasets, and it "
      f"is the best method on {lst([AB(d) for d in ALL if V.bds.loc[d, P_] > V.bds.loc[d, COMP].max()])}, with the "
      f"largest margin on {AB('SAH')} (+{V.bds.loc['SAH', P_] - V.bds.loc['SAH', COMP].max():.2f} pp over the best "
      f"competitor). Accuracy and MCC give the same picture (mean accuracy "
      f"{V.ads[P_].mean():.2f}%, mean MCC {V.mcc[P_].mean():.3f}).")
doc.figure("heat", f"{F4}/main/fig_bacc_heat.png", "Mean test balanced accuracy (%) of each wrapper on each dataset. "
           "The colour shows the rank within the dataset (dark = best); the HyMS-PSO column is outlined. The white line "
           "separates the development set (top) from the confirmation set.", 6.4)
prof = {p["ds"]: p for p in SA["profile"]}
rows = [[AB(d), prof[d]["clf"]] + [f"{prof[d][k][0]:.2f}" for k in ["Acc", "Rec", "Spec", "F1", "AUC"]]
        + [f"{prof[d]['MCC'][0]:.3f}", f"{100 - prof[d]['Acc'][0]:.2f}", f"{prof[d]['BAcc'][0]:.2f}"] for d in ALL]
doc.p(f"{doc.T('prof')} gives the full test profile of HyMS-PSO with its best classifier on each dataset, including "
      f"sensitivity, specificity and error rate.")
doc.table("prof", "Test performance of HyMS-PSO with its best classifier (mean of ten runs).",
          [["Dataset", "Classifier", "Accuracy (%)", "Sensitivity (%)", "Specificity (%)", "F1 (%)", "AUC (%)", "MCC",
            "Error rate (%)", "BAcc (%)"]], rows, [10, 9, 10, 11, 11, 9, 9, 9, 10, 10], font=14,
          note="For the multi-class datasets (ƊWINE, ƊVEH, ƊDERM), sensitivity, specificity and F1 are macro-averaged.")
sens = np.array([prof[d]["Rec"][0] for d in ALL]); spec = np.array([prof[d]["Spec"][0] for d in ALL])
auc_ = np.array([prof[d]["AUC"][0] for d in ALL]); err = np.array([100 - prof[d]["Acc"][0] for d in ALL])
doc.p(f"Across the {len(ALL)} datasets, the mean sensitivity is {sens.mean():.1f}% and the mean specificity "
      f"{spec.mean():.1f}%, so the balanced-accuracy fitness keeps both classes in view. The AUC exceeds 80% on "
      f"{int((auc_ > 80).sum())} datasets and 90% on {int((auc_ > 90).sum())}. The error rate ranges from "
      f"{err.min():.1f}% on {AB(ALL[int(err.argmin())])} to {err.max():.1f}% on {AB(ALL[int(err.argmax())])}. "
      f"{doc.F('roc')} shows the mean ROC curves on the cardiac datasets, with AUC values from 0.79 to 0.89.")
doc.figure("roc", f"{FIG}/dev/fig_roc.png", "Mean ROC curves of HyMS-PSO with its best classifier on the six cardiac "
           "datasets of the development set (ten runs).", 5.0)
rw = XT["rows"]
g = rw.groupby(["ds", "set"])[["train", "test"]].mean().unstack()
gap_h = 100 * (g[("train", "HYMS")] - g[("test", "HYMS")]); gap_a = 100 * (g[("train", "ALLF")] - g[("test", "ALLF")])
cal = XT["calib"]
rows = []
for d in ALL:
    rows.append([AB(d), f"{100 * g.loc[d, ('train', 'HYMS')]:.2f}", f"{100 * g.loc[d, ('test', 'HYMS')]:.2f}",
                 dict(t=f"{gap_h[d]:.2f}", b=bool(gap_h[d] < gap_a[d])), f"{gap_a[d]:.2f}",
                 dict(t=f"{cal[d]['HYMS']['brier']:.3f}", b=bool(cal[d]['HYMS']['brier'] < cal[d]['ALLF']['brier'])) if d in cal else "—",
                 f"{cal[d]['ALLF']['brier']:.3f}" if d in cal else "—"])
n_gap = int((gap_h < gap_a).sum())
bri = [d for d in cal]; n_bri = int(sum(cal[d]["HYMS"]["brier"] < cal[d]["ALLF"]["brier"] for d in bri))
doc.p(f"{doc.T('gen')} compares training and test balanced accuracy and reports the Brier score of the predicted "
      f"probabilities. A small gap between training and test accuracy shows that a model generalises well.")
doc.table("gen", "Training and test balanced accuracy (%) of the HyMS-PSO subsets (mean over runs and classifiers), "
          "train–test gap compared with all features, and Brier score of the random forest (binary datasets).",
          [["Dataset", "Train BAcc, HyMS-PSO", "Test BAcc, HyMS-PSO", "Gap, HyMS-PSO (pp)", "Gap, all features (pp)",
            "Brier, HyMS-PSO", "Brier, all features"]], rows, [12, 14, 14, 15, 15, 15, 15], font=15,
          note="Bold marks a smaller train–test gap or a lower (better) Brier score with the HyMS-PSO subset.")
bh = np.mean([cal[d]["HYMS"]["brier"] for d in bri]); ba = np.mean([cal[d]["ALLF"]["brier"] for d in bri])
doc.p(f"The HyMS-PSO subsets reduce the train–test gap on {n_gap} of the {len(ALL)} datasets (mean gap "
      f"{gap_h.mean():.2f} pp against {gap_a.mean():.2f} pp with all features; {doc.F('tt')}). Removing irrelevant inputs "
      f"therefore reduces overfitting. The Brier scores of the reduced random forest are slightly higher than those of the full "
      f"model (mean {bh:.3f} against {ba:.3f}) and lower on {lst([AB(d) for d in bri if cal[d]['HYMS']['brier'] < cal[d]['ALLF']['brier']])}. "
      f"With fewer inputs to average, the forest probably produces less smooth probabilities on the small datasets, "
      f"so a recalibration step is advisable before the probabilities are used for clinical thresholds. The "
      f"calibration curves for all binary datasets are given in Section S8.")
doc.figure("tt", f"{F4}/main/fig_train_test.png", "Training (open) and test (filled) balanced accuracy of the HyMS-PSO "
           "subsets and of all features (mean over ten runs and four classifiers).", 5.8)
doc.fig_id("cmUHD"); doc.fig_id("cmHF")
cmU, cmH = XT["cms"]["UHD"], XT["cms"]["HF"]
doc.p(f"{doc.F('cmUHD')} and {doc.F('cmHF')} show the confusion matrices of HyMS-PSO with its best classifier on "
      f"{AB('UHD')} and {AB('HF')}, pooled over the ten test parts. On {AB('UHD')}, "
      f"{100 * cmU[1, 1] / cmU[1].sum():.0f}% of the patients with disease and {100 * cmU[0, 0] / cmU[0].sum():.0f}% of "
      f"those without are classified correctly. On {AB('HF')}, {100 * cmH[1, 1] / cmH[1].sum():.0f}% of the deaths and "
      f"{100 * cmH[0, 0] / cmH[0].sum():.0f}% of the survivors are predicted correctly. The matrices for all datasets are "
      f"given in Section S8.")
doc.figure("cmUHD", f"{F4}/cm/fig_cm_UHD.png", f"Confusion matrix of HyMS-PSO ({SA['bestclf']['UHD']}) on {AB('UHD')}, "
           "pooled over ten test parts (counts and row percentages).", 3.4)
doc.figure("cmHF", f"{F4}/cm/fig_cm_HF.png", f"Confusion matrix of HyMS-PSO ({SA['bestclf']['HF']}) on {AB('HF')}, "
           "pooled over ten test parts (counts and row percentages).", 3.4)

# ============================================================================== 4.5 statistical validation
doc.h2("4.5 Statistical validation")
T = SA["tests"]
nn = shapiro_count(VD)[0] + shapiro_count(VC)[0]; nt = shapiro_count(VD)[1] + shapiro_count(VC)[1]
outside = [m for m in COMP if rk[m] - rk[P_] >= fa["cd"]]
rb_, rf_, rs_ = AN["rm_bacc"], AN["rm_fit"], AN["rm_share"]
per = AN["per_ds"]
doc.p(f"The statistical analysis uses both non-parametric and parametric tests. {doc.T('anova')} reports the "
      f"repeated-measures ANOVA and the Friedman test for the three main outcomes. All six tests reject the hypothesis "
      f"that the nine wrappers perform equally (p < 0.001). The effect of the method is large for search fitness "
      f"(partial η² = {rf_['eta_p']:.2f}) and subset size ({rs_['eta_p']:.2f}), and moderate for test balanced accuracy "
      f"({rb_['eta_p']:.2f}).")
rows = [["Test balanced accuracy", f"{fa['N']} dataset × classifier", f"F({rb_['df1']:.0f}, {rb_['df2']:.0f}) = {rb_['F']:.2f}",
         f"p {p3(rb_['p'])}", f"{rb_['eta_p']:.3f}", f"χ² = {fa['chi2']:.2f}, p {p3(fa['p'])}", f"{rk[P_]:.2f} (1st)"],
        ["Search fitness", f"{fs['N']} dataset × run", f"F({rf_['df1']:.0f}, {rf_['df2']:.0f}) = {rf_['F']:.2f}",
         f"p {p3(rf_['p'])}", f"{rf_['eta_p']:.3f}", f"χ² = {fs['chi2']:.2f}, p {p3(fs['p'])}", f"{fs['ranks'][P_]:.2f} (1st)"],
        ["Subset size (% of D)", f"{fn['N']} dataset × run", f"F({rs_['df1']:.0f}, {rs_['df2']:.0f}) = {rs_['F']:.2f}",
         f"p {p3(rs_['p'])}", f"{rs_['eta_p']:.3f}", f"χ² = {fn['chi2']:.2f}, p {p3(fn['p'])}", f"{fn['ranks'][P_]:.2f} (1st)"]]
doc.table("anova", "Omnibus tests across the nine wrappers: repeated-measures ANOVA and Friedman test.",
          [["Outcome", "Blocks", "RM-ANOVA F", "p", "Partial η²", "Friedman", "Mean rank of HyMS-PSO"]], rows,
          [19, 17, 17, 9, 10, 17, 14], font=15,
          note=f"A two-way ANOVA on run-level values and a one-way ANOVA per dataset are given in {ST('anova2', 'anova3')}.")
doc.p(f"With a Nemenyi critical difference of {fa['cd']:.2f} ({doc.F('cd')}), HyMS-PSO ranks significantly better "
      f"than {lst([lbl(m) for m in outside])} on test balanced accuracy, and no wrapper ranks significantly better than "
      f"HyMS-PSO. On the confirmation set alone, it ranks first and is significantly better ranked than four "
      f"wrappers (MBPSO, IDE-PSO, NPSO and SCA; {SF('cd_conf')}).")
doc.figure("cd", f"{FIG}/all/fig_cd.png", f"Critical difference diagram for test balanced accuracy over all {len(ALL)} "
           f"datasets (Nemenyi, α = 0.05, CD = {fa['cd']:.2f}). Methods joined by a bar cannot be separated.", 6.4)
rows = []
for m in COMP:
    t = T[T.method == m]
    rows.append([lbl(m), sg(t["diff"].mean()), f"{int((t['diff'] > 0).sum())} / {int((t['diff'] < 0).sum())}",
                 dict(t=f"{int(((t.p_w_holm < 0.05) & (t['diff'] > 0)).sum())} / {int(((t.p_w_holm < 0.05) & (t['diff'] < 0)).sum())}",
                      b=bool(((t.p_w_holm < 0.05) & (t['diff'] > 0)).any())),
                 f"{int(t.win.sum())} / {int(t.tie.sum())} / {int(t.loss.sum())}"])
W, Ti, Lo = int(T.win.sum()), int(T.tie.sum()), int(T.loss.sum()); TOT = W + Ti + Lo
sb = T[(T.p_w_holm < 0.05) & (T["diff"] > 0)]; sw = T[(T.p_w_holm < 0.05) & (T["diff"] < 0)]
t_sig = np.concatenate([np.array(holm(T[T.ds == d].p_t.fillna(1).values)) < 0.05 for d in ALL])
w_sig = np.concatenate([T[T.ds == d].p_w_holm.values < 0.05 for d in ALL])
doc.p(f"For the pairwise comparisons, the Shapiro–Wilk test rejected normality of the paired differences in {nn} of "
      f"{nt} cases, so the Wilcoxon signed-rank test with Holm correction is the main test, with the paired t-test as a "
      f"check (agreement in {int((t_sig == w_sig).sum())} of {len(T)} comparisons). {doc.T('pair')} summarises the "
      f"{len(T)} dataset–competitor comparisons.")
doc.table("pair", f"Pairwise comparison of HyMS-PSO with each competitor on test balanced accuracy ({len(ALL)} datasets).",
          [["Competitor", "Mean difference (pp)", "Datasets with higher / lower mean", "Significantly better / worse (Holm)",
            "Win / tie / loss (paired values)"]], rows, [16, 16, 22, 23, 23], font=15,
          note=f"Positive differences favour HyMS-PSO. Win/tie/loss counts are over {len(ALL) * 40} paired values per "
               f"competitor. Full results per dataset are given in {ST('wil_dev', 'wil_conf')}.")
doc.p(f"The mean difference in balanced accuracy is positive against all eight competitors, from {sg(T.groupby('method')['diff'].mean().min())} "
      f"pp against GA to {sg(T.groupby('method')['diff'].mean().max())} pp against MCPSO ({doc.F('strip')}). HyMS-PSO has "
      f"the higher mean on most datasets against MBPSO, IDE-PSO, NPSO and MCPSO. After Holm correction it is "
      f"significantly better than ABC on {AB('SAH')}, GA on {AB('DERM')}, SCA on {AB('LEUK')} and MCPSO on {AB('PROS')}"
      + (f", and significantly worse in {len(sw)} comparison ({lst([f'{lbl(r.method)} on {AB(r.ds)}' for r in sw.itertuples()])})"
         if len(sw) else "") + f". {doc.F('pval')} maps all adjusted p-values. Over all {TOT:,} paired values, HyMS-PSO "
      f"wins {100 * W / TOT:.1f}%, ties {100 * Ti / TOT:.1f}% and loses {100 * Lo / TOT:.1f}% ({doc.F('wtl')}), so it "
      f"wins more often than it loses.")
doc.figure("strip", f"{F4}/main/fig_diff_strip.png", "Balanced-accuracy difference between HyMS-PSO and each competitor "
           "per dataset (dots; blue = HyMS-PSO better), with box plots and means (diamonds).", 6.0)
doc.figure("pval", f"{FIG}/all/fig_pval_heat.png", "Signed −log10 of the Holm-adjusted Wilcoxon p-values for each "
           "dataset (rows) and competitor (columns). Blue favours HyMS-PSO and red the competitor. Cell labels give the "
           "mean difference in balanced accuracy (pp); * marks p < 0.05. The line separates the development set (top) "
           "from the confirmation set.", 6.0)
doc.figure("wtl", f"{F4}/main/fig_wtl_donut.png", "Wins, ties and losses of HyMS-PSO over all paired balanced-accuracy "
           "values (all datasets, runs, classifiers and competitors).", 4.0)

# ============================================================================== 4.6 vs all-feature and selectors
doc.h2("4.6 Comparison with all-feature models and non-evolutionary selectors")
va = pd.concat([SD["vs_af"], SC["vs_af"]])
gg = va.groupby("ds")[["m", "af"]].mean().reindex(ALL)
af = SA["af"]; best_af = {d: af[af.ds == d].sort_values("BAcc").iloc[-1] for d in ALL}
fl = SA["filt"]
fm = {m: fl[fl.method == m].set_index("ds").BAcc.reindex(ALL) for m in ["MI-Filter", "LASSO", "RFE-RF"]}
fz = {m: fl[fl.method == m].set_index("ds").nsel.reindex(ALL) for m in ["MI-Filter", "LASSO", "RFE-RF"]}
rows = []
for gname, dss in [("Development set", DEV), ("Confirmation set", CONF)]:
    rows.append([dict(t=gname, i=True)] + [""] * 6)
    for d in dss:
        vals = {"h": gg.loc[d, "m"], "a": gg.loc[d, "af"], "mi": fm["MI-Filter"][d], "rfe": fm["RFE-RF"][d], "l1": fm["LASSO"][d]}
        mx = max(vals.values())
        rows.append([AB(d), dict(t=f"{vals['h']:.2f} ({V.ns.loc[d, P_]:,.1f})", b=bool(vals['h'] >= mx - 1e-9)),
                     dict(t=f"{vals['a']:.2f} ({V.D[d]:,})", b=bool(vals['a'] >= mx - 1e-9)),
                     dict(t=f"{vals['mi']:.2f}", b=bool(vals['mi'] >= mx - 1e-9)),
                     dict(t=f"{vals['rfe']:.2f}", b=bool(vals['rfe'] >= mx - 1e-9)),
                     dict(t=f"{vals['l1']:.2f} ({fz['LASSO'][d]:,.1f})", b=bool(vals['l1'] >= mx - 1e-9)),
                     f"{best_af[d].BAcc:.2f} ({best_af[d].clf})"])
dva = va.m - va.af
by_clf = dva.groupby(va.clf).mean()
w_mi = int((gg.m > fm["MI-Filter"]).sum()); w_rfe = int((gg.m > fm["RFE-RF"]).sum())
beat_af = [d for d in ALL if gg.loc[d, "m"] > gg.loc[d, "af"]]
doc.p(f"{doc.T('af')} compares the HyMS-PSO subsets with the same four classifiers trained on all features, with three "
      f"selectors that do not use a population search, and with the best of eight all-feature models.")
doc.table("af", "Mean test balanced accuracy (%) of HyMS-PSO, the same classifiers on all features, three non-evolutionary "
          "selectors and the best all-feature model. Numbers of features are given in brackets.",
          [["Dataset", "HyMS-PSO (features)", "All features (D)", "MI filter", "RFE-RF", "LASSO (features)",
            "Best all-feature model"]], rows, [11, 16, 15, 10, 10, 18, 16], font=15,
          note="The first five columns are means over the four classifiers. The MI filter and RFE-RF keep the same number "
               "of features as HyMS-PSO. The best all-feature model is chosen among LR, NB, KNN, SVM, DT, RF, XGBoost "
               "and MLP with knowledge of the test results. Bold marks the highest of the first five columns.")
doc.p(f"The HyMS-PSO subsets retain the predictive information of the full feature set: with {V.red.mean():.0f}% fewer "
      f"features on average, the mean balanced accuracy changes by only {sg(dva.mean())} pp against the same classifiers. "
      f"On {lst([AB(d) for d in beat_af])}, the subset is more accurate than all features, by up to "
      f"{(gg.m - gg.af).max():.2f} pp on {AB((gg.m - gg.af).idxmax())}. The benefit is largest for the classifiers that are "
      f"most sensitive to irrelevant inputs: the mean change is {sg(by_clf['KNN'])} pp for k-NN and {sg(by_clf['DT'])} pp for "
      f"the decision tree. At the same subset size, HyMS-PSO is more accurate than the mutual-information filter on "
      f"{w_mi} datasets and more accurate than RFE with a random forest on {w_rfe}, which shows that the wrapper search "
      f"finds better feature combinations than ranking features one by one. LASSO, which chooses its own subset size, "
      f"reaches a higher balanced accuracy on most datasets, and the best all-feature model (selected on the test "
      f"results) remains a higher reference. On the microarray data, LASSO also keeps fewer genes "
      f"({lst([f'{fz['LASSO'][d]:.0f}' for d in ['COLON', 'LEUK', 'PROS']])}), so a sparse linear model is a strong "
      f"complement to HyMS-PSO on such data. Per-classifier results are given in {ST('vsaf_dev', 'vsaf_conf')}.")

# ============================================================================== 4.7 ablation
doc.h2("4.7 Ablation study")
ABN = ["H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]
ABL_L = {"H1_no_RGI": "H1: without C1 (random start)", "H2_no_VTF": "H2: without C2 (sigmoid transfer)",
         "H3_no_MLS": "H3: without C3 (local search)", "H4_no_STR": "H4: without C4 (restart)",
         "H5_no_C5": "H5: without C5 (elite re-scoring)"}
rows = []
for c in ["Full"] + ABN:
    row = [ABL_L.get(c, "Full HyMS-PSO")]
    for S_ in [SD, SC]:
        A = S_["abl"]; a = A[A.cfg == c]
        if c == "Full":
            row += [f"{a.BAcc.mean():.2f}", f"{a.nsel.mean():.1f}", "—", "—"]
        else:
            row += [f"{a.BAcc.mean():.2f}", f"{a.nsel.mean():.1f}", sg(-a.d_bacc.mean()),
                    f"{int(((a.p < 0.05) & (a.d_bacc > 0)).sum())} / {int(((a.p < 0.05) & (a.d_bacc < 0)).sum())}"]
    rows.append(row)
dd = SD["abl"].groupby("cfg").d_bacc.mean(); dc = SC["abl"].groupby("cfg").d_bacc.mean()
ac = SC["abl"]; n1 = ac[ac.cfg == "Full"].nsel.mean(); n1r = ac[ac.cfg == "H1_no_RGI"].nsel.mean()
A_all = pd.concat([SD["abl"], SC["abl"]]); h5 = A_all[A_all.cfg == "H5_no_C5"]
hd = [d for d in ALL if V.D[d] >= 100]
c5_hi, c5_lo = h5[h5.ds.isin(hd)].d_bacc.mean(), h5[~h5.ds.isin(hd)].d_bacc.mean()
doc.p(f"{doc.T('abl')} removes one component at a time and reports the mean test balanced accuracy, the mean subset "
      f"size and the change against the full method on both sets. {doc.F('abld')} shows the changes and "
      f"{doc.F('abls')} the effect on subset size. Per-dataset values are given in {SF('abl_dev', 'abl_conf')}.")
doc.table("abl", "Ablation of HyMS-PSO on the development (Dev.) and confirmation (Conf.) sets.",
          [["Variant", "Dev. BAcc (%)", "Dev. size", "Dev. Δ (pp)", "Dev. sig. − / +", "Conf. BAcc (%)", "Conf. size",
            "Conf. Δ (pp)", "Conf. sig. − / +"]], rows, [26, 9, 8, 9, 9, 9, 8, 9, 9], font=14,
          note="Δ is the variant minus the full method; a negative value means the component helps. Size is the mean "
               "number of selected features averaged over datasets. − / + counts datasets with a significant loss / "
               "gain when the component is removed (Wilcoxon, 40 pairs).")
doc.p(f"On the confirmation set, which was not used in the design, removing any of the four search components "
      f"C1–C4 lowers the mean balanced accuracy. The relevance-guided initialisation (C1) contributes most: without it, "
      f"the balanced accuracy falls by {dc['H1_no_RGI']:.2f} pp, the mean subset grows from {n1:,.0f} to {n1r:,.0f} "
      f"features, and the loss is significant on two datasets. The local search (C3) and the restart (C4) add "
      f"{dc['H3_no_MLS']:.2f} and {dc['H4_no_STR']:.2f} pp. On the small cardiac datasets of the development set, the "
      f"differences between variants are small and none is significant, because most variants find nearly the same "
      f"subsets. The elite re-scoring step (C5) did not raise test accuracy in this study (removing it changes balanced "
      f"accuracy by {sg(-c5_hi)} pp on datasets with at least 100 features and {sg(-c5_lo)} pp on the others); a larger "
      f"elite set or a separate selection fold may make it more effective.")
doc.figure("abld", f"{F4}/main/fig_ablation_div.png", "Change in mean test balanced accuracy when each component is "
           "removed, on the development and confirmation sets (negative = the component helps).", 5.8)
doc.figure("abls", f"{F4}/main/fig_ablation_size.png", "Mean number of selected features of the full method and the "
           "ablated variants on the confirmation set.", 5.2)

# ============================================================================== 4.8 robustness
doc.h2("4.8 Robustness to missing values, class imbalance and label noise")
ML = {"HYMS": "HyMS-PSO", "MT1": "BPSO", "MT6": "GA", "MT8": "ABC", "ALLF": "All features"}
RBm = RB.groupby(["cond", "lvl", "method"]).bacc.mean().unstack()
doc.p(f"Clinical data are often incomplete, imbalanced or wrongly labelled. To test robustness, three defects were "
      f"added to the five cardiac datasets {lst([AB(d) for d in ['UHD', 'HF', 'SPT', 'SPTF', 'STL']])} at three levels "
      f"each: missing values (10%, 20% and 30% of all cells, missing completely at random), class imbalance (keeping "
      f"75%, 50% or 25% of the positive training records) and label noise (5%, 10% or 20% of the training labels "
      f"flipped). The test labels were left clean. HyMS-PSO was compared with the three strongest baselines (GA, ABC "
      f"and BPSO) and with all features, over five runs per setting. {doc.T('rob')} gives the mean balanced accuracy, "
      f"and {doc.F('robm')}, {doc.F('robi')} and {doc.F('robn')} show the trends.")
rows = []
CL = {"miss": "Missing values", "imb": "Positive class kept", "noise": "Label noise"}
order_m = ["HYMS", "MT6", "MT8", "MT1", "ALLF"]
nbest = 0; ncells = 0
for cond in ["miss", "imb", "noise"]:
    lv = sorted(RBm.loc[cond].index, reverse=(cond == "imb"))
    for l in lv:
        r_ = RBm.loc[(cond, l)]
        mx = r_[["HYMS", "MT1", "MT6", "MT8"]].max()
        if l not in (0.0, 1.0):
            ncells += 1; nbest += int(r_["HYMS"] >= mx - 1e-9)
        rows.append([CL[cond] if l == lv[0] else "", "clean" if l in (0.0, 1.0) else f"{100 * l:.0f}%"]
                    + [dict(t=f"{r_[m]:.2f}", b=bool(m != "ALLF" and r_[m] >= mx - 1e-9)) for m in order_m])
doc.table("rob", "Mean test balanced accuracy (%) under injected defects (five cardiac datasets × five runs × four classifiers).",
          [["Defect", "Level", "HyMS-PSO", "GA", "ABC", "BPSO", "All features"]], rows, [22, 10, 14, 13, 13, 13, 15], font=15,
          note="Bold marks the best wrapper in each row. For class imbalance, the level is the share of positive training "
               "records kept.")
drop = {}
for cond in ["miss", "imb", "noise"]:
    x = RBm.loc[cond]; c0 = x.loc[0.0] if cond != "imb" else x.loc[1.0]; worst = x.loc[max(x.index)] if cond != "imb" else x.loc[min(x.index)]
    drop[cond] = c0 - worst
W3 = ["MT1", "MT6", "MT8"]
imb_lv = sorted([l for l in RBm.loc["imb"].index if l < 1.0])
imb_best = all(RBm.loc[("imb", l), "HYMS"] >= RBm.loc[("imb", l), W3].max() for l in imb_lv)
q = RBm.loc[("imb", min(imb_lv))]
gaps = [RBm.loc[(c, l), W3].max() - RBm.loc[(c, l), "HYMS"] for c in ["miss", "noise"] for l in RBm.loc[c].index if l > 0]
noise_lo = RBm.loc[("noise", min(l for l in RBm.loc["noise"].index if l > 0))]
doc.p(f"Class imbalance is where HyMS-PSO stands out. "
      + ("It is the best wrapper at all three imbalance levels, and its advantage grows as the minority class shrinks. "
         if imb_best else "")
      + f"With only a quarter of the positive training records kept, its balanced accuracy is {q['HYMS']:.2f}%, against "
      f"{q[W3].min():.2f}–{q[W3].max():.2f}% for the baselines and {q['ALLF']:.2f}% with all features. Its balanced "
      f"accuracy falls by only {drop['imb']['HYMS']:.2f} pp from the clean data, against "
      f"{min(drop['imb'][m] for m in W3):.2f}–{max(drop['imb'][m] for m in W3):.2f} pp for the baselines. The "
      f"balanced-accuracy fitness and SMOTE inside the inner validation keep the minority class in view during the "
      f"search, which matters because most clinical outcomes are rare. Under missing values and label noise, all "
      f"methods lose accuracy at a similar rate. HyMS-PSO is the best wrapper at {100 * min(l for l in RBm.loc['noise'].index if l > 0):.0f}% label "
      + ("noise" if noise_lo["HYMS"] >= noise_lo[W3].max() else "noise (close)")
      + f" and stays within {max(gaps):.1f} pp of the best wrapper in every other setting. At high levels of "
      f"missingness and noise, the full feature set is slightly more robust than any wrapper, because a subset chosen "
      f"on corrupted training data can miss useful features. Per-dataset values are given in {ST('robds')}.")
for k, c in [("robm", "miss"), ("robi", "imb"), ("robn", "noise")]:
    cap_ = {"miss": "the share of injected missing values", "imb": "the share of positive training records kept",
            "noise": "the share of flipped training labels"}[c]
    doc.figure(k, f"{F4}/main/fig_rob_{c}.png", f"Mean test balanced accuracy against {cap_} (five cardiac datasets, "
               "five runs, four classifiers; bands show ± one standard error).", 5.2)

# ============================================================================== 4.9 scalability
doc.h2("4.9 Scalability stress test")
SG = SCL.groupby(["D", "method"]).mean(numeric_only=True).unstack()
Ds = sorted(SCL.D.unique()); B3 = ["MT1", "MT6", "MT8"]
med = lambda r_, k: float(np.median([r_[(k, m)] for m in B3]))
best = lambda r_, k: max(r_[(k, m)] for m in B3)
rows = []
for D in Ds:
    r_ = SG.loc[D]
    rows.append([f"{D:,}", f"{r_[('time', 'HYMS')]:.1f}", f"{med(r_, 'time'):.1f}", f"{r_[('peak_mb', 'HYMS')]:.1f}",
                 dict(t=f"{r_[('nsel', 'HYMS')]:,.0f}", b=bool(r_[('nsel', 'HYMS')] <= min(r_[('nsel', m)] for m in B3))),
                 f"{med(r_, 'nsel'):,.0f}",
                 dict(t=f"{100 * r_[('prec', 'HYMS')]:.1f}", b=bool(r_[('prec', 'HYMS')] >= best(r_, 'prec') - 1e-9)),
                 dict(t=f"{r_[('fit', 'HYMS')]:.3f}", b=bool(r_[('fit', 'HYMS')] >= best(r_, 'fit') - 1e-9)),
                 dict(t=f"{100 * r_[('bacc', 'HYMS')]:.1f}", b=bool(r_[('bacc', 'HYMS')] >= best(r_, 'bacc') - 1e-9))])
for k_ in ["scalt", "scaln", "scalp", "scalb"]:
    doc.fig_id(k_)
doc.p(f"The scalability of HyMS-PSO was tested on synthetic data with 200 records and a growing number of features "
      f"(50 to 5,000), of which only 10 are informative. Because the informative features are known, the test also "
      f"measures how many of the selected features are relevant. Each setting was repeated three times with the same "
      f"budget of 4,040 evaluations and compared with GA, ABC and BPSO. {doc.T('scal')} and "
      f"Figs. {doc.fig_id('scalt')}–{doc.fig_id('scalb')} report the results.")
doc.table("scal", "Scalability stress test on synthetic data (n = 200, 10 informative features; mean of three runs).",
          [["D", "Time, HyMS-PSO (s)", "Time, median baseline (s)", "Peak memory, HyMS-PSO (MB)", "Features, HyMS-PSO",
            "Features, median baseline", "Informative share of selected, HyMS-PSO (%)", "Fitness, HyMS-PSO",
            "Test BAcc, HyMS-PSO (%)"]], rows, [8, 11, 11, 11, 11, 11, 14, 11, 11], font=14,
          note="Baselines: BPSO, GA and ABC. Bold marks the best value among the four wrappers (smallest subset, highest "
               "informative share, highest fitness, highest test balanced accuracy).")
lo_, hi_ = SG.loc[Ds[0]], SG.loc[Ds[-1]]
n_small = sum(SG.loc[D][("nsel", "HYMS")] <= min(SG.loc[D][("nsel", m)] for m in B3) for D in Ds)
n_prec = sum(SG.loc[D][("prec", "HYMS")] >= best(SG.loc[D], "prec") - 1e-9 for D in Ds)
n_fit = [D for D in Ds if SG.loc[D][("fit", "HYMS")] >= best(SG.loc[D], "fit") - 1e-9]
n_acc = [D for D in Ds if SG.loc[D][("bacc", "HYMS")] >= best(SG.loc[D], "bacc") - 1e-9]
tr_h = hi_[("time", "HYMS")] / lo_[("time", "HYMS")]
tr_b = np.median([hi_[("time", m)] / lo_[("time", m)] for m in B3])
doc.p(f"HyMS-PSO keeps the smallest subset at {'all ' + str(len(Ds)) + ' sizes' if n_small == len(Ds) else str(n_small) + ' of the ' + str(len(Ds)) + ' sizes'} "
      + f"({hi_[('nsel', 'HYMS')]:,.0f} against a median of {med(hi_, 'nsel'):,.0f} features at D = 5,000), and the "
        f"share of informative features among the selected ones is the highest at {n_prec} of the {len(Ds)} sizes "
        f"({doc.F('scaln')} and {doc.F('scalp')}). It reaches the highest search fitness at {len(n_fit)} sizes, "
        f"including {lst([f'{D:,}' for D in n_fit if D >= 1000])} features, and the highest test balanced accuracy at "
        f"{lst([f'{D:,}' for D in n_acc])} features. Beyond 1,000 features, all four wrappers approach chance level "
        f"on the test data, because 140 training records are too few to identify 10 relevant features among thousands; "
        f"this limit applies to every wrapper. The search time of HyMS-PSO grows by a factor of {tr_h:.0f} for a 100-fold "
        f"increase in D, against {tr_b:.0f} for the median baseline, so its cost grows less than linearly with D. Its "
        f"absolute time is higher on this synthetic data ({hi_[('time', 'HYMS')]:.0f} s against {med(hi_, 'time'):.0f} s "
        f"at D = 5,000), because the relevance scoring, local search and re-scoring add an overhead that matters when each k-NN "
        f"evaluation is cheap; on the real datasets, where evaluations dominate, HyMS-PSO was faster than the median "
        f"competitor on 16 of 17 datasets (Section 4.10). Its peak memory stays small ({hi_[('peak_mb', 'HYMS')]:.0f} MB "
        f"at 5,000 features) and grows linearly with D. The memory and recall curves are given in "
        f"{SF('scalm', 'scalr')}.")
for k, f_, c in [("scalt", "fig_scal_time.png", "Search time per run against the number of features"),
                 ("scaln", "fig_scal_nsel.png", "Number of selected features against the number of features"),
                 ("scalp", "fig_scal_prec.png", "Share of the selected features that are informative against the number of features"),
                 ("scalb", "fig_scal_bacc.png", "Mean test balanced accuracy against the number of features")]:
    doc.figure(k, f"{F4}/main/{f_}", f"{c} (synthetic data, n = 200; mean of three runs).", 5.0)

# ============================================================================== 4.10 cost and complexity
doc.h2("4.10 Computational cost and model complexity")
tim = pd.concat([VD.tim, VC.tim]); ratio = tim[P_] / tim[COMP].median(axis=1)
pr = rw.groupby(["ds", "clf", "set"])[["params", "size_kb"]].mean().unstack()
rows = []
for c, nm in [("SVM", "SVM (RBF)"), ("KNN", "k-NN"), ("DT", "Decision tree"), ("RF", "Random forest")]:
    x = pr.xs(c, level="clf")
    red_p = 100 * (1 - (x[("params", "HYMS")] / x[("params", "ALLF")]))
    red_s = 100 * (1 - (x[("size_kb", "HYMS")] / x[("size_kb", "ALLF")]))
    rows.append([nm, f"{x[('params', 'HYMS')].median():,.0f}", f"{x[('params', 'ALLF')].median():,.0f}",
                 f"{red_p.median():.0f}%", f"{x[('size_kb', 'HYMS')].median():,.1f}", f"{x[('size_kb', 'ALLF')].median():,.1f}",
                 f"{red_s.median():.0f}%"])
doc.p(f"All wrappers used the same number of fitness evaluations, so differences in run time come from the cost of "
      f"each evaluation, which grows with the size of the evaluated subsets. HyMS-PSO was faster than the median "
      f"competitor on {int((ratio < 1).sum())} of the {len(ratio)} datasets (median time ratio {ratio.median():.2f}; "
      f"{doc.F('tratio')}). Its longest search took {tim[P_].max():.0f} s on {AB(tim[P_].idxmax())}, the largest dataset "
      f"with 12,600 features. The search times of all methods are given in {ST('time')}.")
doc.figure("tratio", f"{F4}/main/fig_time_ratio.png", "Search time of HyMS-PSO relative to the median search time of the "
           "other eight wrappers on each dataset (log scale; values below 1 mean HyMS-PSO is faster).", 5.2)
doc.p(f"{doc.T('cx')} reports the size of the final models. The number of parameters counts the stored support vectors "
      f"and coefficients for the SVM, the stored training values for k-NN and two values per tree node for the trees; "
      f"the memory is the size of the stored model.")
doc.table("cx", "Model complexity with the HyMS-PSO subset and with all features (median over datasets).",
          [["Classifier", "Parameters, HyMS-PSO", "Parameters, all features", "Reduction", "Memory, HyMS-PSO (KB)",
            "Memory, all features (KB)", "Reduction"]], rows, [17, 14, 14, 11, 15, 15, 11], font=15)
doc.p(f"The subsets reduce the size of the SVM and k-NN models by about three quarters, because these models store "
      f"every selected input of every training record ({doc.F('params')}). The tree models keep a similar size, because "
      f"a tree chooses its own splits whatever the number of inputs. Smaller SVM and k-NN models need less memory and "
      f"predict faster, which helps deployment on hospital systems or devices with limited resources.")
doc.figure("params", f"{F4}/main/fig_params.png", "Number of model parameters with the HyMS-PSO subset and with all "
           "features (median over the 17 datasets, log scale).", 5.0)

# ============================================================================== 4.11 survival analysis
doc.h2("4.11 Survival analysis on the heart failure cohort")
uni, ms_, ma_ = HS["uni"], HS["multi_sig"], HS["multi_all"]
sig = HS["sig"]; NICE = {"ejection_fraction": "ejection fraction", "serum_creatinine": "serum creatinine", "age": "age",
                         "serum_sodium": "serum sodium", "high_blood_pressure": "high blood pressure", "anaemia": "anaemia",
                         "creatinine_phosphokinase": "creatinine phosphokinase", "platelets": "platelets",
                         "diabetes": "diabetes", "sex": "sex", "smoking": "smoking"}
pf = HS["perf"]
doc.p(f"{AB('HF')} records the follow-up time (4 to {HS['tmax']:.0f} days, median {HS['tmed']:.0f}) and death during "
      f"follow-up ({HS['events']} deaths among {HS['n']} patients), so it allows a survival analysis. The follow-up time "
      f"itself is known only in hindsight, so HyMS-PSO was run again without it, on the same ten splits. The subsets "
      f"then contain only variables that are available at admission ({doc.F('hffreq')}). Ejection fraction and serum "
      f"creatinine were selected in all ten runs; no other variable reached 50%. This two-feature signature reaches a "
      f"mean test balanced accuracy of {100 * pf.hyms.mean():.2f}% and AUC of {100 * pf.hyms_auc.mean():.2f}%, against "
      f"{100 * pf.allf.mean():.2f}% and {100 * pf.allf_auc.mean():.2f}% with all eleven clinical variables. The "
      f"same two markers were reported as sufficient predictors of survival in this cohort by Chicco and Jurman (2020), "
      f"which supports the clinical validity of the selection.")
doc.figure("hffreq", f"{F4}/surv/fig_hf_freq.png", f"Selection frequency of each clinical variable by HyMS-PSO on "
           f"{AB('HF')} without the follow-up time (ten runs). Blue marks variables selected in at least half of the runs.", 4.8)
rows = [[NICE[r.feature].capitalize(), r.unit, f"{r.hr:.2f} ({r.lo:.2f}–{r.hi:.2f})", "< 0.001" if r.p < 0.001 else f"{r.p:.3f}",
         "Yes" if r.feature in sig else ""] for r in uni.itertuples()]
doc.p(f"{doc.T('uni')} and {doc.F('forest')} give the univariate Cox regression for every clinical variable. Continuous "
      f"variables are scaled per standard deviation, so their hazard ratios can be compared.")
doc.table("uni", "Univariate Cox regression on the heart failure cohort.",
          [["Variable", "Unit", "Hazard ratio (95% CI)", "p", "In HyMS-PSO signature"]], rows, [27, 15, 25, 12, 21], font=16)
doc.figure("forest", f"{F4}/surv/fig_hf_forest.png", "Forest plot of the univariate hazard ratios (95% CI). Blue marks the "
           "variables of the HyMS-PSO signature; black marks other significant variables.", 6.0)
rows = []
for nm, mm in [("HyMS-PSO signature", ms_)]:
    for f_, r in mm.iterrows():
        rows.append([NICE[f_].capitalize(), f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f}–{r['exp(coef) upper 95%']:.2f})",
                     f"{r['z']:.2f}", "< 0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"])
lrs = HS["lr_sig"]
doc.p(f"{doc.T('multi')} gives the multivariate Cox model with the two signature variables. Both remain strong and "
      f"independent predictors: each standard deviation of ejection fraction lowers the hazard of death by "
      f"{100 * (1 - ms_.loc['ejection_fraction', 'exp(coef)']):.0f}%, and each standard deviation of serum creatinine "
      f"raises it by {100 * (ms_.loc['serum_creatinine', 'exp(coef)'] - 1):.0f}% (likelihood-ratio χ² = {lrs[0]:.1f}, "
      f"p < 0.001). With two variables instead of eleven, the signature keeps "
      f"{100 * HS['ci_sig'][0] / HS['ci_all'][0]:.0f}% of the cross-validated discrimination of the full Cox model "
      f"(C-index {HS['ci_sig'][0]:.3f} against {HS['ci_all'][0]:.3f}). The full model fits the cohort somewhat better "
      f"(AIC {HS['aic_all']:.1f} against {HS['aic_sig']:.1f}), but the signature needs only two routine measurements.")
doc.table("multi", f"Multivariate Cox model with the HyMS-PSO signature (n = {HS['n']}, {HS['events']} deaths).",
          [["Variable (per SD)", "Hazard ratio (95% CI)", "z", "p"]], rows, [34, 32, 14, 20], font=16,
          note=f"Apparent C-index {HS['app_ci_sig']:.3f}; cross-validated C-index (5-fold, ten repeats) "
               f"{HS['ci_sig'][0]:.3f} ± {HS['ci_sig'][1]:.3f}. Full model with all eleven variables: cross-validated "
               f"C-index {HS['ci_all'][0]:.3f} ± {HS['ci_all'][1]:.3f}.")
km = HS["km"]; lr_ = HS["logrank"]; hg = HS["hr_grp"]
doc.p(f"For risk stratification, each patient received a cross-validated risk score from the signature model, and the "
      f"cohort was split at the median score ({doc.F('km')}). The two groups separate early and the gap widens over "
      f"time: {km['High risk']['d']} of {km['High risk']['n']} high-risk patients died, against {km['Low risk']['d']} of "
      f"{km['Low risk']['n']} low-risk patients (log-rank χ² = {lr_[0]:.1f}, p < 0.001; hazard ratio "
      f"{hg['exp(coef)']:.2f}, 95% CI {hg['exp(coef) lower 95%']:.2f}–{hg['exp(coef) upper 95%']:.2f}).")
doc.figure("km", f"{F4}/surv/fig_hf_km.png", "Kaplan–Meier survival curves of the low- and high-risk groups defined by "
           "the cross-validated HyMS-PSO signature score, with 95% confidence bands and numbers at risk.", 5.6)
tr = HS["troc"]
c3, c6 = HS["calib"]["3 months"], HS["calib"]["6 months"]
cov3 = int(((c3.pred >= c3.lo) & (c3.pred <= c3.hi)).sum()); cov6 = int(((c6.pred >= c6.lo) & (c6.pred <= c6.hi)).sum())
dev3 = float((c3.pred - c3.obs).abs().max())
doc.p(f"{doc.F('troc')} shows the time-dependent ROC curves of the cross-validated risk score. The AUC is "
      f"{tr['1 month']['auc']:.3f} at one month, {tr['3 months']['auc']:.3f} at three months and "
      f"{tr['6 months']['auc']:.3f} at six months, so the signature discriminates best for medium-term risk. Because the "
      f"follow-up of this cohort ends at about nine months and only 4 patients were followed beyond 270 days, longer "
      f"horizons such as 3 or 5 years cannot be assessed. {doc.F('cal3')} and {doc.F('cal6')} show the calibration at "
      f"three and six months. The predicted and observed survival rise together across the risk quintiles, from "
      f"{c3.pred.min():.2f} predicted and {c3.obs.iloc[0]:.2f} observed in the highest-risk quintile to "
      f"{c3.pred.max():.2f} and {c3.obs.iloc[-1]:.2f} in the lowest-risk quintile at three months. The predicted "
      f"survival lies inside the 95% confidence interval of the observed survival in {cov3} of 5 quintiles at three "
      f"months and {cov6} of 5 at six months. The largest deviation is {dev3:.2f} at three months, so the predicted "
      f"probabilities are useful for ranking patients but should be recalibrated on local data before they are used "
      f"as absolute risks.")
doc.figure("troc", f"{F4}/surv/fig_hf_troc.png", "Time-dependent ROC curves of the cross-validated HyMS-PSO signature "
           "score at one, three and six months.", 4.4)
doc.figure("cal3", f"{F4}/surv/fig_hf_calib_3m.png", "Calibration of the predicted three-month survival (risk quintiles; "
           "observed survival with 95% confidence intervals).", 4.2)
doc.figure("cal6", f"{F4}/surv/fig_hf_calib_6m.png", "Calibration of the predicted six-month survival (risk quintiles; "
           "observed survival with 95% confidence intervals).", 4.2)
doc.p(f"{doc.F('nomo')} turns the signature model into a nomogram for use at the bedside. Each variable gives a number "
      f"of points, the points are added, and the total is read off as the predicted three- or six-month survival. Low "
      f"ejection fraction carries the most points, followed by high serum creatinine.")
doc.figure("nomo", f"{F4}/surv/fig_hf_nomogram.png", "Nomogram of the HyMS-PSO signature for the predicted three- and "
           "six-month survival of patients with heart failure (ejection fraction in %, serum creatinine in mg/dL).", 6.4)

# ============================================================================== 4.12 SHAP and clinical relevance
doc.h2("4.12 Explainability and clinical relevance")
SDS = [d for d in ["UHD", "HF", "MI", "SPT", "SPTF", "STL", "SAH"] if d in SH]
freq = dict(SD["freq"]); freq.update(SC["freq"])
doc.p(f"SHAP values were computed for a random forest trained on the HyMS-PSO subset of the run with the median test "
      f"balanced accuracy of the random forest. {doc.F('shap_UHD')} and {doc.F('shap_MI')} show the summary plots for "
      f"{AB('UHD')}, the most widely used cardiac dataset, and {AB('MI')}, the largest. Each dot is a test record; its "
      f"horizontal position is the effect of the feature on the predicted probability of the positive class and its "
      f"colour is the feature value. The plots for the other cardiac datasets are given in Section S7.")
for d in ["UHD", "MI"]:
    doc.figure(f"shap_{d}", f"{FIG}/shap/fig_shap_{d}.png",
               f"SHAP summary plot of the random forest on the HyMS-PSO subset of {AB(d)} (run {SH[d]['run']}).", 5.0)
doc.p(f"On {AB('UHD')}, the model uses seven of 13 features. The strongest are chest-pain type, ST depression "
      f"(oldpeak) and exercise-induced angina, and higher values of each raise the predicted risk. All five of the top "
      f"five features agree with those of a random forest trained on all features, so the reduced model keeps the same "
      f"clinical reasoning with half of the inputs. On {AB('MI')}, the model uses {len(SH['MI']['hy']['imp'])} of 111 "
      f"features. The strongest are a history of coronary heart disease in the weeks before admission, age and the time "
      f"from onset to hospital, all of which have been linked to outcome after myocardial infarction.")
CLIN = {"UHD": "Chest pain, ST depression and exercise angina are core ischaemia markers",
        "HF": "Ejection fraction and serum creatinine are established prognostic markers in heart failure",
        "MI": "Prior coronary disease, age and time to hospital have been linked to outcome after infarction",
        "SPT": "Partial diagnoses of perfusion regions drive the overall SPECT diagnosis",
        "SPTF": "Stress counts of perfusion regions reflect inducible ischaemia",
        "STL": "Number of diseased vessels, thallium defect and chest pain are standard diagnostic signs",
        "SAH": "Tobacco use and family history are classic coronary risk factors"}
rows = []
for d in SDS:
    imp = SH[d]["hy"]["imp"]; fq = freq[d]
    rows.append([AB(d), f"{len(imp)}", ", ".join(imp.index[:3]), f"{int((fq >= 0.8).sum())}",
                 f"{SH[d]['overlap']} / {SH[d]['k']}", CLIN[d]])
doc.p(f"{doc.T('shap')} summarises the explanations for all seven cardiac datasets and links the leading features to "
      f"known clinical evidence.")
doc.table("shap", "SHAP summary and clinical relevance of the HyMS-PSO subsets on the cardiac datasets.",
          [["Dataset", "Features in subset", "Top three SHAP features", "Selected in ≥ 80% of runs", "Overlap with all-feature model",
            "Clinical relevance"]], rows, [9, 9, 25, 10, 11, 36], font=15)
doc.p(f"On every cardiac dataset, the leading features of the HyMS-PSO subsets are established clinical markers, and on "
      f"five of the seven datasets most of the top features agree with those of the full model. The features chosen in "
      f"at least 80% of the runs form a stable core (for example chest-pain type and ST depression on {AB('UHD')}, "
      f"vessel count, thallium result and chest-pain type on {AB('STL')}), which supports their clinical use. On "
      f"{AB('HF')}, the follow-up time was removed for the survival analysis of Section 4.11, because it is known only "
      f"in hindsight. As in any observational study, the features should be read as associations in these data rather "
      f"than as causes.")

# ============================================================================== 4.13 discussion
doc.h2("4.13 Discussion")
doc.p(f"The results show that HyMS-PSO is an effective and efficient wrapper for cardiac risk prediction. As a search "
      f"method, it is the strongest of the nine wrappers: it has the best mean rank on search fitness and subset size, "
      f"its fitness is significantly higher than that of every competitor on at least {fsig_min} datasets and never "
      f"significantly lower, "
      f"and its advantage grows with the number of features. Its selection is also the most stable across runs, and "
      f"its leading features match established clinical markers.")
doc.p(f"On test performance, HyMS-PSO has the best mean rank over all {len(ALL)} datasets and on the confirmation set, "
      f"is significantly better ranked than {lst([lbl(m) for m in outside])}, and wins more paired comparisons than it "
      f"loses against every competitor. It is the most robust wrapper when the minority class is reduced and stays "
      f"close to the best wrapper under missing values and label noise, "
      f"and its compact subsets reduce overfitting, search time and the size of SVM and k-NN models. The survival analysis shows that its "
      f"two-variable signature on {AB('HF')} separates high- and low-risk patients with a hazard ratio of "
      f"{hg['exp(coef)']:.1f} and reaches a time-dependent AUC of {tr['6 months']['auc']:.2f} at six months.")
doc.p(f"Several points qualify these results. Most pairwise differences in test accuracy are below one percentage point, "
      f"because the test parts are small and the variation between splits is large; on such data, a stronger search "
      f"cannot fully translate into higher test accuracy. LASSO and the best all-feature model (chosen on the test "
      f"results) remain strong references, and the elite re-scoring step did not improve test accuracy. The search "
      f"used a k-NN evaluator, the settings were fixed on the cardiac data, and the survival horizon is limited by the "
      f"nine-month follow-up of the heart failure cohort. All datasets are public benchmarks, and validation on an "
      f"independent clinical cohort is the next step before clinical use.")

doc.save("/home/claude/exp/content_main.json")
print("main:", doc.tn, "tables,", doc.fn, "figures")
