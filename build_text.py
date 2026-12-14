"""Build the new tables (27-32), section 4.13 text, Discussion, Limitations, Conclusion and new references.
Writes /home/claude/rev/numbers.json (numbers_core.json + text)."""
import os, glob, json, pickle
import numpy as np, pandas as pd

E = "/home/claude/exp/results_extra"; RES = "/home/claude/exp/results_rev"
CL = ["SVM", "KNN", "DT", "RF"]
mb = lambda e: float(np.mean([e[c]["BAcc"] for c in CL])) * 100
J = json.load(open("/home/claude/exp/numbers_core.json"))
NUM = pickle.load(open("/home/claude/exp/rev_numbers.pkl", "rb"))
SL = pickle.load(open("/home/claude/exp/rev_strict_loso.pkl", "rb"))
GAM = pickle.load(open("/home/claude/exp/rev_gamma.pkl", "rb"))
f2 = lambda x: f"{x:.2f}"
XX = "XX"
W17 = [9638]
LABD = {"UHD": "ƊUHD", "HFNT": "ƊHF", "MI": "ƊMI", "SPT": "ƊSPT", "SPTF": "ƊSPTF", "STL": "ƊSTL", "SAH": "ƊSAH", "SON": "ƊSON", "ION": "ƊION",
        "WDBC": "ƊWDBC", "HEP": "ƊHEP", "WINE": "ƊWINE", "VEH": "ƊVEH", "DERM": "ƊDERM", "COLON": "ƊCOLON", "LEUK": "ƊLEUK", "PROS": "ƊPROS"}
DSS = list(LABD)
NEWT = []

# ---------------- Table 27: embedded selectors
emb = NUM["emb"].set_index("ds")
def load_filt(ds):
    fs = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{E}/filt_{ds}_r*.pkl"))]
    return fs if len(fs) == 10 else None
PUB_HY = {"MI": (67.05, 27.5), "COLON": (77.50, 572.3), "LEUK": (88.01, 1793.3), "PROS": (86.43, 3280.6)}
rows = []; t27 = {}
for ds in DSS:
    if ds in emb.index and ds not in ("MI",):
        r = emb.loc[ds]
        v = dict(hy=(100 * r.hyms, r.hyms_n), la=(100 * r.LASSO, r.LASSO_n), en=(100 * r.ENET, r.ENET_n), ss=(100 * r.STABSEL, r.STABSEL_n))
    else:
        fs = load_filt(ds)
        hy = PUB_HY.get(ds, (np.nan, np.nan))
        if fs is None:
            v = dict(hy=hy, la=(np.nan, np.nan), en=(np.nan, np.nan), ss=(np.nan, np.nan))
        else:
            g = lambda k: (np.mean([mb(f[k]["eval"]) for f in fs]), np.mean([f[k]["nsel"] for f in fs]))
            v = dict(hy=hy, la=g("LASSO"), en=g("ENET"), ss=g("STABSEL"))
    t27[ds] = v
    fmt = lambda t: XX if np.isnan(t[0]) else (f"{t[0]:.2f} ({t[1]:,.1f})" if t[1] < 1000 else f"{t[0]:.2f} ({t[1]:,.0f})")
    accs = [v[k][0] for k in ["hy", "la", "en", "ss"]]
    best = int(np.nanargmax(accs)) if not all(np.isnan(accs)) else -1
    rows.append(dict(v=[LABD[ds], fmt(v["hy"]), fmt(v["la"]), fmt(v["en"]), fmt(v["ss"])], bold=(best + 1,) if best >= 0 else ()))
low = [d for d in DSS if d not in ("COLON", "LEUK", "PROS")]
def mean_of(key, dl):
    vals = [t27[d][key] for d in dl if not np.isnan(t27[d][key][0])]
    return (np.mean([a for a, _ in vals]), np.mean([b for _, b in vals])) if vals else (np.nan, np.nan)
hy_better = [d for d in DSS if not np.isnan(t27[d]["la"][0]) and t27[d]["hy"][0] > max(t27[d][k][0] for k in ["la", "en", "ss"])]
J["T27_HYBETTER"] = ", ".join(LABD[d] for d in hy_better)
ratio = [t27[d]["la"][1] / t27[d]["hy"][1] for d in low if not np.isnan(t27[d]["la"][0])]
J["T27_RATIO"] = f"{np.median(ratio):.1f}"
micro = {d: t27[d] for d in ["COLON", "LEUK", "PROS"]}
def micro_txt():
    out = []
    for d, v in micro.items():
        if np.isnan(v["la"][0]): out.append(f"{LABD[d]}: {XX}")
        else: out.append(f"{LABD[d]}: {v['la'][1]:.0f} to {max(v['en'][1], v['ss'][1]):.0f} features at {min(v['la'][0], v['en'][0], v['ss'][0]):.1f}–{max(v['la'][0], v['en'][0], v['ss'][0]):.1f}%")
    return "; ".join(out)
NEWT.append(dict(
    text_before=f"Table 27 compares HyMS-PSO with LASSO, elastic net and stability selection, which choose their own subset size. On the cardiac and other low-dimensional datasets, the embedded selectors kept a median of {J['T27_RATIO']} times as many features as HyMS-PSO and were more accurate on most datasets, usually by less than 3 pp. HyMS-PSO was more accurate than all three on {J['T27_HYBETTER'] or XX}. On the gene-expression data, the embedded selectors kept far fewer genes and were clearly more accurate ({micro_txt()}; HyMS-PSO: 572 to 3,281 genes at 77.5–88.0%). Subsets of several hundred genes are not compact in a practical sense.",
    caption="Table 27. Mean test balanced accuracy (%) of HyMS-PSO and three embedded selectors, with the mean number of selected features in brackets (ten runs, four classifiers).",
    header=["Dataset", "HyMS-PSO", "LASSO", "Elastic net", "Stability selection"], rows=rows, widths=[1638, 2000, 2000, 2000, 2000],
    note="Elastic net: L1 ratio chosen from 0.2, 0.5 and 0.8 by five-fold CV. Stability selection: 50 half-samples, selection threshold 0.6, C from the LASSO fit. Bold marks the highest value in each row. ƊHF without follow-up time.",
    text_after="These results suggest when the wrapper is worth its extra cost. HyMS-PSO is most useful when the feature space is moderate (tens to about a hundred variables), when the final model is non-linear and when a small and stable core of measurements matters more than the last fraction of accuracy. On very wide data, a sparse linear model, or a filter step before the wrapper, is the better choice."))

# ---------------- Table 28: gamma
gg = GAM.groupby(["ds", "gamma"])[["bacc", "n"]].mean()
rows = []
for ds in ["UHD", "HFNT", "SPT", "SPTF", "STL", "SAH"]:
    rows.append(dict(v=[LABD[ds]] + [f"{gg.loc[(ds, g), 'bacc']:.2f} ({gg.loc[(ds, g), 'n']:.1f})" for g in [0.7, 0.8, 0.9, 0.95, 0.99]]))
mg = GAM.groupby("gamma")[["bacc", "rel"]].mean()
rows.append(dict(v=["Mean (size in % of D)"] + [f"{mg.loc[g, 'bacc']:.2f} ({mg.loc[g, 'rel']:.1f}%)" for g in [0.7, 0.8, 0.9, 0.95, 0.99]]))
NEWT.append(dict(
    text_before=f"The fitness weight γ sets the balance between accuracy and subset size (Table 28 and Fig. 38). Larger γ gave larger subsets and, on average, a slightly higher balanced accuracy: from {mg.loc[0.7,'bacc']:.1f}% at γ = 0.70 to {mg.loc[0.99,'bacc']:.1f}% at γ = 0.99, while the mean subset grew from {mg.loc[0.7,'rel']:.0f}% to {mg.loc[0.99,'rel']:.0f}% of the features. The main setting γ = 0.90 was fixed before the experiments, without tuning, as a value that gives accuracy most of the weight while still rewarding smaller subsets; it lies in the middle of this trade-off. The best weight differed between datasets, so one weight is a compromise. For data of very different sizes, γ could be tuned on the training part or replaced by a multi-objective search that returns the whole trade-off curve.",
    caption="Table 28. Sensitivity of HyMS-PSO to the fitness weight γ: mean test balanced accuracy (%) with the mean number of selected features in brackets (ten runs, four classifiers).",
    header=["Dataset", "γ = 0.70", "γ = 0.80", "γ = 0.90", "γ = 0.95", "γ = 0.99"], rows=rows, widths=[1638, 1600, 1600, 1600, 1600, 1600],
    note="γ = 0.90 is the main setting. ƊHF without follow-up time."))
J["FIG38_CAPTION"] = "Fig. 38. Trade-off between subset size and test balanced accuracy for five values of the fitness weight γ on six cardiac datasets (mean of ten runs; large dots: γ = 0.90; ƊHF without follow-up time)."

# ---------------- Table 29: leave-one-site-out
L = SL["loso"]
g = L.groupby(["site", "m"]).bacc.mean().unstack("m")
SN = {"cleveland": "Cleveland (303; 139)", "hungarian": "Hungarian (294; 106)", "switzerland": "Switzerland (123; 115)", "va": "VA Long Beach (200; 149)"}
cols = ["HYMS", "MT1", "MT6", "MT8", "LASSO", "ALLF"]
rows = []
for s in ["cleveland", "hungarian", "switzerland", "va"]:
    vals = [g.loc[s, m] for m in cols]
    rows.append(dict(v=[SN[s]] + [f2(x) for x in vals], bold=(int(np.argmax(vals)) + 1,)))
mm = [g[m].mean() for m in cols]
rows.append(dict(v=["Mean over sites"] + [f2(x) for x in mm], bold=(int(np.argmax(mm)) + 1,)))
nfe = L.groupby("m").n.mean()
J["LOSO_HY"] = f2(mm[0]); J["LOSO_ALL"] = f2(mm[5]); J["LOSO_LASSO"] = f2(mm[4])
J["SITE_ACC"] = f"{NUM['site_acc']:.2f}"
NEWT.append(dict(
    text_before=f"When a whole site was held out (Table 29), the balanced accuracy of every model fell clearly below its random-split value; for HyMS-PSO it fell from 73.85% to {J['LOSO_HY']}%. All features ({J['LOSO_ALL']}%) and LASSO ({J['LOSO_LASSO']}%) transferred better than any wrapper, and HyMS-PSO was the best of the four wrappers. The Swiss site, with 94% prevalence and no cholesterol values, is hard to predict, and the VA site gave the lowest accuracy. A random forest identified the site from the 13 variables with a balanced accuracy of {J['SITE_ACC']}, so site information is present in the pooled data. The random-split results on ƊUHD therefore overstate performance at a new hospital.",
    caption="Table 29. Leave-one-site-out evaluation on ƊUHD: mean test balanced accuracy (%) on the held-out site (five search seeds, four classifiers).",
    header=["Held-out site (n; with disease)", "HyMS-PSO", "BPSO", "GA", "ABC", "LASSO", "All features"], rows=rows,
    widths=[2338, 1200, 1200, 1200, 1200, 1200, 1300],
    note=f"Training on the other three sites; pre-processing fitted on the training sites. Mean subset sizes: HyMS-PSO {nfe['HYMS']:.1f}, BPSO {nfe['MT1']:.1f}, GA {nfe['MT6']:.1f}, ABC {nfe['MT8']:.1f}, LASSO {nfe['LASSO']:.1f} of 13. Bold marks the best model in each row."))

# ---------------- Table 30: pre-processing, admission-time MI, strict budget
def prep(mode, ds):
    fs = sorted(glob.glob(f"{E}/prep_{mode}_{ds}_r*.pkl"))
    out = [(int(p.split("_r")[-1][:-4]), pickle.load(open(p, "rb"))) for p in fs]
    return out
def main_runs(ds, runs):
    return {r: pickle.load(open(f"{RES}/{ds}_r{r}.pkl", "rb")) for r in runs}
rows = []; T30 = {}
for ds, nm in [("UHD", "ƊUHD"), ("MIA", "ƊMI (admission)")]:
    for mode, lab in [("main", "Main protocol"), ("nested", "Imputation and scaling refitted in each inner fold"), ("median", "Median and mode imputation"), ("indicator", "Missingness indicators added")]:
        if mode == "main":
            pr = prep("median", ds); runs = [r for r, _ in pr] or list(range(1, 11 if ds == "UHD" else 6))
            if ds == "MIA":
                mr = [(r, pickle.load(open(f"{E}/mia_MIA_r{r}.pkl", "rb"))) for r in runs if os.path.exists(f"{E}/mia_MIA_r{r}.pkl")]
                if len(mr) < len(runs) or not mr:
                    rows.append(dict(v=[nm, lab, XX, XX, XX, "—"])); continue
                hy = np.mean([mb(m["fs"]["HYMS"]["eval"]) for _, m in mr]); n = np.mean([m["fs"]["HYMS"]["mask"].sum() for _, m in mr]); af = np.mean([mb(m["fs"]["ALLF"]["eval"]) for _, m in mr])
                T30[(ds, "main")] = {r: m["fs"]["HYMS"]["mask"] for r, m in mr}
            else:
                mr = main_runs(ds, runs)
                hy = np.mean([mb(m["fs"]["HYMS"]["eval"]) for m in mr.values()]); n = np.mean([m["fs"]["HYMS"]["nsel"] for m in mr.values()]); af = np.mean([mb(m["base"]) for m in mr.values()])
                T30[(ds, "main")] = {r: m["fs"]["HYMS"]["mask"] for r, m in mr.items()}
            rows.append(dict(v=[nm, lab, f2(hy), f"{n:.1f}", f2(af), "—"]))
            continue
        pr = prep(mode, ds)
        need = 10 if ds == "UHD" else 5
        if len(pr) < need or (ds, "main") not in T30:
            rows.append(dict(v=[nm, lab, XX, XX, XX, XX])); continue
        hy = np.mean([mb(r["eval"]) for _, r in pr]); n = np.mean([r["nsel"] for _, r in pr]); af = np.mean([mb(r["allf"]) for _, r in pr])
        jac = []
        for run, r in pr:
            m0 = T30[(ds, "main")].get(run)
            if m0 is None: continue
            m1 = r["mask"][:len(m0)]
            jac.append((m0 & m1).sum() / max(1, (m0 | m1).sum()))
        rows.append(dict(v=[nm, lab, f2(hy), f"{n:.1f}", f2(af), f"{np.mean(jac):.2f}"]))
        T30[(ds, mode)] = (hy, n, af, np.mean(jac))
# admission-time MI against other methods
mr = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{E}/mia_MIA_r*.pkl"))]
if len(mr) == 10:
    for m, lab in [("HYMS", "HyMS-PSO"), ("MT6", "GA"), ("MT8", "ABC"), ("LASSO", "LASSO"), ("ALLF", "All features")]:
        rows.append(dict(v=["ƊMI (admission), 10 runs", lab, f2(np.mean([mb(r["fs"][m]["eval"]) for r in mr])), f"{np.mean([r['fs'][m]['mask'].sum() for r in mr]):.1f}", "—", "—"]))
    J["MIA_HY"] = f2(np.mean([mb(r["fs"]["HYMS"]["eval"]) for r in mr])); J["MIA_ALL"] = f2(np.mean([mb(r["fs"]["ALLF"]["eval"]) for r in mr]))
    J["MIA_GA"] = f2(np.mean([mb(r["fs"]["MT6"]["eval"]) for r in mr])); J["MIA_ABC"] = f2(np.mean([mb(r["fs"]["MT8"]["eval"]) for r in mr]))
    J["MIA_LASSO"] = f2(np.mean([mb(r["fs"]["LASSO"]["eval"]) for r in mr])); J["MIA_N"] = f"{np.mean([r['fs']['HYMS']['mask'].sum() for r in mr]):.1f}"
else:
    for k in ["MIA_HY", "MIA_ALL", "MIA_GA", "MIA_ABC", "MIA_LASSO", "MIA_N"]: J[k] = XX
st = SL["strict"]
rows.append(dict(v=["13 datasets", "Strict cap of 4,035 search calls", f2(st.strict.mean()), f"{st.ns.mean():.1f}", "—", f"{st.same.mean():.2f} (identical)"]))
rows.append(dict(v=["13 datasets", "Main protocol (same runs)", f2(st.orig.mean()), f"{st.no.mean():.1f}", "—", "—"]))
def pv(ds, mode, i):
    v = T30.get((ds, mode)); return XX if v is None else (f2(v[i]) if i != 1 else f"{v[i]:.1f}")
NEWT.append(dict(
    text_before=f"Table 30 shows the effect of the pre-processing choices. On ƊUHD, refitting imputation and scaling inside every inner fold gave {pv('UHD','nested',0)}% balanced accuracy against 73.85% with the main protocol, and the subsets overlapped with the main ones by a mean Jaccard index of {pv('UHD','nested',3)}. Median and mode imputation changed the balanced accuracy to {pv('UHD','median',0)}%. Adding missingness indicators raised it to {pv('UHD','indicator',0)}%, but this gain is not a property of the method: in ƊUHD, missing cholesterol marks the Swiss site, where 94% of patients have disease, so the indicator carries site information that would not transfer to a new hospital. On admission-time ƊMI, the three pre-processing variants gave {pv('MIA','nested',0)}%, {pv('MIA','median',0)}% and {pv('MIA','indicator',0)}%. On ƊMI restricted to the 102 inputs known at admission, HyMS-PSO reached {J['MIA_HY']}% with {J['MIA_N']} features, against {J['MIA_ALL']}% with all features, {J['MIA_GA']}% for GA, {J['MIA_ABC']}% for ABC and {J['MIA_LASSO']}% for LASSO. With the strict budget, the subsets were identical in 128 of 130 runs. Artificial missingness in Section 4.8 was missing completely at random, while clinical missingness often depends on the patient and on the decision to order a test, so these results do not cover informative missingness.",
    caption="Table 30. Effect of pre-processing, admission-time inputs and the strict evaluation budget on HyMS-PSO (mean test balanced accuracy, %, four classifiers).",
    header=["Data", "Setting", "HyMS-PSO BAcc", "Subset size", "All features BAcc", "Overlap with main subsets (Jaccard)"], rows=rows,
    widths=[1838, 2600, 1300, 1100, 1300, 1500],
    note="ƊUHD: ten runs; ƊMI (admission): runs 1–5 for the pre-processing rows and ten runs for the method comparison. Overlap is computed on the original variables of the same split."))

# ---------------- Table 31: testing cost
cst = NUM["cost"]
rows = []
LAB = dict(MT1="BPSO", MT2="MBPSO", MT3="IDE-PSO", MT4="NPSO", MT5="MCPSO", MT6="GA", MT7="SCA", MT8="ABC", HYMS="HyMS-PSO", LASSO="LASSO", ALL="All features")
for m in ["ALL", "LASSO", "HYMS", "MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8"]:
    a = cst[(cst.ds == "UHD") & (cst.method == m)].iloc[0]; b = cst[(cst.ds == "STL") & (cst.method == m)].iloc[0]
    rows.append(dict(v=[LAB[m], f"{a.cost:.1f}", f2(a.bacc), f"{b.cost:.1f}", f2(b.bacc)], bold=(0,) if m == "HYMS" else ()))
cu = cst.set_index(["ds", "method"])
J["COST_UHD_HY"] = f"{cu.loc[('UHD','HYMS'),'cost']:.1f}"; J["COST_UHD_ALL"] = f"{cu.loc[('UHD','ALL'),'cost']:.1f}"
J["COST_UHD_RED"] = f"{100*(1-cu.loc[('UHD','HYMS'),'cost']/cu.loc[('UHD','ALL'),'cost']):.0f}"
J["COST_STL_HY"] = f"{cu.loc[('STL','HYMS'),'cost']:.1f}"; J["COST_STL_RED"] = f"{100*(1-cu.loc[('STL','HYMS'),'cost']/cu.loc[('STL','ALL'),'cost']):.0f}"
wr = [m for m in ["MT1","MT2","MT3","MT4","MT5","MT6","MT7","MT8"]]
J["COST_UHD_WR_MIN"] = f"{min(cu.loc[('UHD',m),'cost'] for m in wr):.1f}"; J["COST_UHD_WR_MAX"] = f"{max(cu.loc[('UHD',m),'cost'] for m in wr):.1f}"
J["COST_UHD_RANK"] = int(1 + sum(cu.loc[('UHD', m), 'cost'] > cu.loc[('UHD', 'HYMS'), 'cost'] for m in wr))
# selection frequency of costly UHD variables
R_uhd = [pickle.load(open(f"{RES}/UHD_r{r}.pkl", "rb")) for r in range(1, 11)]
names = R_uhd[0]["names"]
fh = pd.Series(np.mean([r["fs"]["HYMS"]["mask"] for r in R_uhd], 0), index=names)
fo = pd.Series(np.mean([[r["fs"][m]["mask"] for m in wr] for r in R_uhd], (0, 1)), index=names)
J["UHD_FREQ_HY"] = {k: round(float(v), 2) for k, v in fh.items()}; J["UHD_FREQ_OTH"] = {k: round(float(v), 2) for k, v in fo.items()}
NEWT.append(dict(
    text_before=f"Feature count and testing cost are not the same (Table 31). On ƊUHD, the HyMS-PSO subsets cost {J['COST_UHD_HY']} Canadian dollars per patient on average, {J['COST_UHD_RED']}% less than the full set ({J['COST_UHD_ALL']}), but more than the subsets of every other wrapper ({J['COST_UHD_WR_MIN']} to {J['COST_UHD_WR_MAX']}). HyMS-PSO kept the exercise-test and thallium-scan variables more often (exercise angina in {100*fh['exang']:.0f}% of runs against {100*fo['exang']:.0f}% for the other wrappers, thallium result in {100*fh['thal']:.0f}% against {100*fo['thal']:.0f}%). On ƊSTL, its subsets cost {J['COST_STL_HY']} dollars, {J['COST_STL_RED']}% less than the full set and close to the other wrappers. Fewer features therefore do not guarantee lower testing cost. A fitness that penalises measured cost, as in [73], would be needed to minimise cost directly.",
    caption="Table 31. Mean testing cost per patient (Canadian dollars, fee schedule of [77]) and mean test balanced accuracy (%) of the selected subsets on ƊUHD and ƊSTL.",
    header=["Method", "ƊUHD cost", "ƊUHD BAcc", "ƊSTL cost", "ƊSTL BAcc"], rows=rows, widths=[2438, 1800, 1800, 1800, 1800],
    note="Costs of tests that share a procedure (blood sample; exercise ECG; thallium scan) are counted once, with the discounted price for the second and later tests [77]. Mean over ten runs."))

# ---------------- Table 32: subgroups
sb = NUM["sub"]
rows = []
for ds, lab in [("UHD", "ƊUHD"), ("HFNT", "ƊHF")]:
    for gname, levs in ([("site", ["Cleveland", "Hungarian", "Switzerland", "VA Long Beach"]), ("sex", ["female", "male"]), ("age", ["< 55", ">= 55"])] if ds == "UHD" else [("sex", ["female", "male"]), ("age", ["< 65", ">= 65"])]):
        for lev in levs:
            a = sb[(sb.ds == ds) & (sb.group == gname) & (sb.level == lev)]
            h = a[a.model == "HYMS"].iloc[0]; f = a[a.model == "ALL"].iloc[0]
            nice = {"female": "Women", "male": "Men", "< 55": "Age < 55", ">= 55": "Age ≥ 55", "< 65": "Age < 65", ">= 65": "Age ≥ 65"}.get(lev, lev)
            rows.append(dict(v=[lab, nice, f"{int(h.n)} ({int(h.pos)})", f"{h.sens:.2f}", f"{h.spec:.2f}", f"{f.sens:.2f}", f"{f.spec:.2f}"]))
NEWT.append(dict(
    text_before="Table 32 reports sensitivity and specificity by subgroup, pooled over the ten test parts. On ƊUHD, specificity was low at the Swiss (0.62) and VA (0.33) sites and in patients aged 55 years or older (0.59), where most patients had disease, and sensitivity was low in women (0.57). On ƊHF, sensitivity was about 0.60 in every subgroup, so about four in ten deaths were missed at the default threshold. The subgroups are small, and the values describe these data rather than validated subgroup performance. Before any clinical use, decision thresholds would have to be chosen with the cost of a missed death or missed disease in mind, and performance would have to be checked in each relevant group.",
    caption="Table 32. Sensitivity and specificity of HyMS-PSO and all features by subgroup (mean of the four classifiers, pooled over ten test parts).",
    header=["Data", "Subgroup", "n (with event)", "HyMS-PSO sensitivity", "HyMS-PSO specificity", "All features sensitivity", "All features specificity"], rows=rows,
    widths=[1038, 1500, 1300, 1450, 1450, 1450, 1450],
    note="Event: disease (ƊUHD) or death (ƊHF, without follow-up time). Default classification thresholds."))
J["NEWT"] = NEWT
J["N_UHD_NESTED"] = pv("UHD", "nested", 0); J["N_UHD_NESTED_J"] = pv("UHD", "nested", 3)
J["N_UHD_MED"] = pv("UHD", "median", 0); J["N_UHD_IND"] = pv("UHD", "indicator", 0)
J["S413_END"] = "Taken together, these checks show that the main findings hold under a strict budget and under other pre-processing choices, that the fitness weight sets the expected trade-off between size and accuracy, and that site shift, testing cost and subgroup differences are real limits of the random-split results."

# ---------------- Discussion, limitations, conclusion
J["DISCUSSION"] = (
    "This study tested whether a relevance-guided, memetic multi-swarm wrapper can select compact, stable and clinically meaningful predictor sets without a clear loss of predictive performance. The results support this aim only in part. HyMS-PSO found the best search fitness and the smallest subsets on average, and its selections were the most stable across runs. Its test balanced accuracy, however, was similar to that of the strongest wrappers. It shared the best mean rank with ABC, its mean was 0.08 percentage points above GA, and no pairwise difference was significant once the dataset was used as the unit of analysis. Within datasets, the corrected resampled tests found no significant difference at all. The first place on the confirmation set is an aggregate result, not a win on each dataset. The value of HyMS-PSO therefore lies in smaller and more stable subsets at a similar accuracy, not in higher accuracy. "
    "Even this advantage is relative. A mean stability of 0.281 means that runs share only a core of variables, and on the gene-expression data LASSO, elastic net and stability selection kept far fewer genes with higher accuracy. A wrapper such as HyMS-PSO is most useful when the feature space is moderate, when a non-linear classifier is wanted and when a small, stable core of measurements matters more than the last fraction of accuracy. For very wide data, a sparse linear model or a filter step before the search is the better choice. "
    f"Feature count is also not testing cost: on ƊUHD, the HyMS-PSO subsets cost {J['COST_UHD_RED']}% less than the full set but more than those of the other wrappers. The ablation showed a clear benefit only for the relevance-guided start, mainly through smaller subsets on large feature spaces, and the elite re-scoring step did not improve test accuracy. Holding out a whole site lowered the balanced accuracy of every model on ƊUHD by about eight percentage points, which shows how much the random-split results depend on mixing sites. "
    "In heart failure, HyMS-PSO re-identified ejection fraction and serum creatinine, the two markers reported earlier for the same cohort [23]. This agreement supports the plausibility of the selection. It is, however, a confirmation in the same data, not new clinical evidence, and the two-marker Cox model discriminated less well than the full model and than the model with age. Uses such as early risk screening or support in choosing which measurements to collect remain hypotheses until the models are validated and recalibrated in independent cohorts and judged by clinicians.")
J["LIMITATIONS"] = (
    "This study has several limitations. All datasets are public, and most are small. The confirmation datasets are mostly not cardiac, so they test the transfer of the settings, not clinical generalisation. The ten repeated splits overlap and are internal validations; the leave-one-site-out analysis on ƊUHD is the only test of transfer between centres, and it showed a clear loss. The development pilot used the same records as the development evaluation, so the development results are optimistic. Imputation, scaling and relevance ranks were fitted on the whole outer training part rather than inside each inner fold; the nested check changed the results only slightly, but it covered two datasets. Nominal variables were treated as numeric codes in the k-NN distance and in SMOTE, and the artificial missingness was completely at random. The search used a k-NN evaluator and a fixed fitness weight, and other evaluators or weights favour other subsets. "
    f"Split-level records were not re-run for {J['NB_GREY']}, so the corrected within-dataset tests do not cover these datasets. The heart failure cohort has 299 patients and about nine months of follow-up, the proportional hazards assumption was borderline for ejection fraction, and the nomogram was built and evaluated on the same patients. HyMS-PSO optimised feature count rather than testing cost, decision thresholds and the consequences of false negatives were not studied, subgroup analyses were small, and no clinician has yet assessed the explanations. "
    "Future work will validate the models in prospective hospital cohorts with external calibration, add a cost-aware fitness, compare HyMS-PSO with cost-sensitive and sparse selectors such as the penalty-embedded genetic algorithm [73], redesign or remove the elite re-scoring step and involve cardiologists in judging the selected predictors.")
J["CONCLUSION"] = (
    "This study presented HyMS-PSO, a multi-swarm feature selection framework for compact clinical models in cardiology. It combines known search elements: an informed start, a stable binary update, local refinement, recovery from stagnation and a final re-scoring step. On 17 datasets, it found the best search fitness and the smallest and most stable subsets on average, with test balanced accuracy similar to that of the strongest wrappers. Its subsets used 73% fewer features at a small mean loss in accuracy, while sparse linear models remained better on gene-expression data. In heart failure, it re-identified two routine markers known from earlier work. HyMS-PSO is therefore a useful tool for building compact candidate models for cardiac risk screening. These models must be validated in independent clinical cohorts before they are used in practice.")
J["NEW_REFS"] = [
    "[73] T. Stephan and V. Mishra, “A penalty-embedded genetic algorithm for interpretable clinical feature selection in heart disease prediction,” Healthcare Analytics, vol. 9, p. 100458, 2026, doi: 10.1016/j.health.2026.100458.",
    "[74] C. Nadeau and Y. Bengio, “Inference for the generalization error,” Machine Learning, vol. 52, no. 3, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.",
    "[75] H. Zou and T. Hastie, “Regularization and variable selection via the elastic net,” Journal of the Royal Statistical Society: Series B, vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.",
    "[76] N. Meinshausen and P. Bühlmann, “Stability selection,” Journal of the Royal Statistical Society: Series B, vol. 72, no. 4, pp. 417–473, 2010, doi: 10.1111/j.1467-9868.2010.00740.x.",
    "[77] P. D. Turney, “Cost-sensitive classification: Empirical evaluation of a hybrid genetic decision tree induction algorithm,” Journal of Artificial Intelligence Research, vol. 2, pp. 369–409, 1995, doi: 10.1613/jair.120.",
    "[78] P. M. Grambsch and T. M. Therneau, “Proportional hazards tests and diagnostics based on weighted residuals,” Biometrika, vol. 81, no. 3, pp. 515–526, 1994, doi: 10.1093/biomet/81.3.515.",
    "[79] D. S. Kerby, “The simple difference formula: An approach to teaching nonparametric correlation,” Comprehensive Psychology, vol. 3, art. 11.IT.3.1, 2014, doi: 10.2466/11.IT.3.1.",
]
json.dump(J, open("/home/claude/rev/numbers.json", "w"), ensure_ascii=False, indent=0, default=str)
missing = json.dumps(J, ensure_ascii=False, default=str).count("XX")
print("numbers.json written; XX placeholders:", missing)
for t in NEWT:
    print(t["caption"][:60]); print("  ", t["text_before"][:400])
