"""Collect every number used in the revised manuscript and response into numbers.json.
Missing late results give 'XX' so that the pipeline can be tested before all runs end."""
import os, glob, json, pickle
import numpy as np, pandas as pd
from scipy import stats

E = "/home/claude/exp/results_extra"; RES = "/home/claude/exp/results_rev"
CL = ["SVM", "KNN", "DT", "RF"]
MT = ["MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8", "HYMS"]
LAB = dict(MT1="BPSO", MT2="MBPSO", MT3="IDE-PSO", MT4="NPSO", MT5="MCPSO", MT6="GA", MT7="SCA", MT8="ABC", HYMS="HyMS-PSO")
mb = lambda e: float(np.mean([e[c]["BAcc"] for c in CL])) * 100
S = pickle.load(open("/home/claude/exp/rev_stats.pkl", "rb"))
NUM = pickle.load(open("/home/claude/exp/rev_numbers.pkl", "rb"))
TS = pickle.load(open("/home/claude/exp/rev_tables_swapped.pkl", "rb"))
AB = pickle.load(open("/home/claude/exp/rev_abl.pkl", "rb"))
ROB = pickle.load(open("/home/claude/exp/rev_rob.pkl", "rb"))
GAM = pickle.load(open("/home/claude/exp/rev_gamma.pkl", "rb"))
SL = pickle.load(open("/home/claude/exp/rev_strict_loso.pkl", "rb"))
J = {}
f2 = lambda x: f"{x:.2f}"
sgn = lambda x: f"{x:+.2f}".replace("-", "−")

# ---------------- Table 14
W = S["T"].pivot(index="ds", columns="method", values="bacc")
DEV = ["UHD", "HFNT", "MI", "SPT", "SPTF", "STL"]; CONF = ["SAH", "SON", "ION", "WDBC", "HEP", "WINE", "VEH", "DERM", "COLON", "LEUK", "PROS"]
T14 = {"ƊHF": [f2(W.loc["HFNT", m]) for m in MT], "bold_HF": int(np.argmax(W.loc["HFNT", MT].values))}
md = W.loc[DEV, MT].mean(); ma = W.loc[DEV + CONF, MT].mean(); rk = S["fr_bacc_all"]["ranks"][MT]
T14["Mean, development"] = [f2(v) for v in md]; T14["bold_Mean, development"] = int(np.argmax(md.values))
T14["Mean, all"] = [f2(v) for v in ma]; T14["bold_Mean, all"] = int(np.argmax(ma.round(2).values))
T14["Friedman rank, all"] = [f2(v) for v in rk]; T14["bold_Friedman rank, all"] = int(np.argmin(rk.values))
J["T14"] = T14
# ---------------- Tables 15, 16, 19 (HF row)
h = NUM["t15_HFNT"]
J["T15_HF"] = [h["clf"], f2(100 * h["Acc"]), f2(100 * h["Sens"]), f2(100 * h["Spec"]), f2(100 * h["F1"]), f2(100 * h["AUC"]), f"{h['MCC']:.3f}", f2(100 * h["Err"]), f2(100 * h["BAcc"])]
h = NUM["t16_HFNT"]
J["T16_HF"] = [f2(100 * h["train"]), f2(100 * h["test"]), f2(100 * h["gap"]), f2(100 * h["gap_all"]), f"{h['brier_h']:.3f}", f"{h['brier_a']:.3f}"]
J["T16_HF_bold"] = [None, None, True if h["gap"] < h["gap_all"] else None, None, True if h["brier_h"] < h["brier_a"] else None, None]
h = NUM["t19_HFNT"]
J["T19_HF"] = [f"{100*h['hyms']:.2f} (2.8)", f"{100*h['allf']:.2f} (11)", f2(100 * h["MI-Filter"]), f2(100 * h["RFE-RF"]), f"{100*h['LASSO']:.2f} ({h['LASSO_n']:.1f})", f"{100*h['best_v']:.2f} ({h['best']})"]
# ---------------- Table 18 (dataset level + NB counts)
NB = S["NB"]; NB = NB[~NB.ds.isin(["HF", "MIA"])]
J["NB_N"] = int(NB.ds.nunique()); J["NB_TOTAL"] = int(len(NB))
grey = [d for d in DEV + CONF if d not in set(NB.ds)]
J["NB_GREY"] = ", ".join("Ɗ" + d for d in grey)
P = S["pw_bacc"].set_index("comp")
rows = []
for m in MT[:-1]:
    r = P.loc[m]; nb = NB[NB.comp == m]
    better = int(((nb.p_holm < 0.05) & (nb["diff"] > 0)).sum()); worse = int(((nb.p_holm < 0.05) & (nb["diff"] < 0)).sum())
    rows.append([LAB[m], f"{sgn(r['mean'])} ({sgn(r.lo)} to {sgn(r.hi)})", f"{int(r.higher)} / {int(r.lower)}", f"{r.p_holm:.2f}; {r.rb:.2f}", f"{better} / {worse}"])
J["T18"] = rows
# ---------------- counts: highest fitness / smallest subset
Wf = S["T"].pivot(index="ds", columns="method", values="fit").loc[DEV + CONF, MT]
Wr = S["T"].pivot(index="ds", columns="method", values="rel").loc[DEV + CONF, MT]
J["FIT_BEST"] = int((Wf["HYMS"] >= Wf.max(axis=1) - 1e-9).sum())
J["FIT_BEST_STRICT"] = int(((Wf["HYMS"] > Wf[MT[:-1]].max(axis=1) + 1e-9)).sum())
J["SIZE_BEST"] = int((Wr["HYMS"] <= Wr.min(axis=1) + 1e-9).sum())
# ---------------- Table 20
conf_pub = dict(FULL=(82.19, 518.1), H1_no_RGI=(81.29, 930.2), H2_no_VTF=(82.12, 539.1), H3_no_MLS=(81.80, 562.8), H4_no_STR=(81.93, 518.0), H5_no_C5=(82.27, 518.0))
T20 = []
for v in ["FULL", "H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]:
    a = AB[v]; cb, cs = conf_pub[v]
    if v == "FULL":
        T20.append([f2(a["dev_bacc"]), f"{a['dev_size']:.1f}", "—", "—", f2(cb), f"{cs:.1f}", "—", "—"])
    else:
        ds_ = a["dev_sig"]; cs_ = a["conf_sig"]
        T20.append([f2(a["dev_bacc"]), f"{a['dev_size']:.1f}", sgn(a["dev_bacc"] - AB["FULL"]["dev_bacc"]), f"{ds_[0]} / {ds_[1]}", f2(cb), f"{cs:.1f}", sgn(cb - 82.19), f"{cs_[0]} / {cs_[1]}"])
J["T20"] = T20
# ---------------- Table 21
tab, c0 = ROB["tab"], ROB["clean"]
order = [("miss", None), ("miss", 0.1), ("miss", 0.2), ("miss", 0.3), ("imb", None), ("imb", 0.75), ("imb", 0.5), ("imb", 0.25), ("noise", None), ("noise", 0.05), ("noise", 0.1), ("noise", 0.2)]
T21 = []
for cond, lvl in order:
    v = c0 if lvl is None else tab.loc[(cond, lvl)]
    vals = [v[m] for m in ["HYMS", "MT6", "MT8", "MT1", "ALLF"]]
    T21.append([f2(x) for x in vals] + [int(np.argmax(vals[:4]))])
J["T21"] = T21
# ---------------- C5 diagnostics
c = NUM["c5"]; c = c[~c.ds.isin(["HF"])]
J.update(C5_CHANGED=int(c.changed.sum()), C5_RUNS=int(len(c)), C5_IND_PRE=f"{100*c.ind_pre.mean():.2f}", C5_IND_POST=f"{100*c.ind_post.mean():.2f}",
         C5_TEST_PRE=f"{100*c.test_pre.mean():.2f}", C5_TEST_POST=f"{100*c.test_post.mean():.2f}",
         C5_GAP_PRE=f"{100*(c.inner_pre - c.test_pre).mean():.2f}", C5_GAP_POST=f"{100*(c.inner_post - c.test_post).mean():.2f}",
         C5_TIME=f"{100*(c.c5_time / c.t_total).median():.1f}")
# ---------------- scalability at 12,600
sc = [pickle.load(open(p, "rb")) for p in glob.glob(f"{E}/scal_D12600_*.pkl")]
if sc:
    sc = pd.DataFrame(sc)
    hy = sc[sc.m == "HYMS"]; bl = sc[sc.m != "HYMS"]
    med = lambda col: float(bl.groupby("m")[col].mean().median())
    J.update(SC_T=f"{hy.time.mean():.1f}", SC_TB=f"{med('time'):.1f}", SC_MEM=f"{hy.peak_mb.mean():.1f}", SC_MEMB=f"{med('peak_mb'):.1f}",
             SC_N=f"{hy.nsel.mean():,.0f}", SC_NB=f"{med('nsel'):,.0f}", SC_PREC=f"{100*hy.prec.mean():.1f}", SC_BACC=f"{hy.bacc.mean():.1f}",
             SC_TMI=f"{hy.t_mi.mean():.1f}", SC_TC5=f"{hy.t_c5.mean():.2f}", SC_FIT=f"{hy.fit.mean():.3f}", SC_NRUNS=f"{len(hy)}/{len(bl)}")
    J["T22_ROW"] = ["12,600", J["SC_T"], J["SC_TB"], J["SC_MEM"], J["SC_N"], J["SC_NB"], J["SC_PREC"], J["SC_FIT"], J["SC_BACC"]]
else:
    for k in ["SC_T", "SC_TB", "SC_MEM", "SC_MEMB", "SC_N", "SC_NB", "SC_PREC", "SC_BACC", "SC_TMI", "SC_TC5", "SC_FIT"]:
        J[k] = "XX"
    J["T22_ROW"] = ["12,600"] + ["XX"] * 8
# ---------------- ROC range (cardiac, best classifier)
from sklearn.metrics import roc_auc_score
roc = {}
for ds in ["UHD", "HFNT", "SPT", "SPTF", "STL"]:
    Rr = [pickle.load(open(f"{RES}/{ds}_r{r}.pkl", "rb")) for r in range(1, 11)]
    best = max(CL, key=lambda c_: np.mean([r["fs"]["HYMS"]["eval"][c_]["BAcc"] for r in Rr]))
    roc[ds] = (best, float(np.mean([r["fs"]["HYMS"]["eval"][best]["AUC"] for r in Rr])))
mih = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{E}/mih_MI_r*.pkl"))]
if len(mih) == 10:
    roc["MI"] = ("SVM", float(np.mean([r["eval"]["SVM"]["AUC"] for r in mih])))
J["ROC"] = roc
J["ROC_MIN"] = f"{min(v[1] for v in roc.values()):.2f}"; J["ROC_MAX"] = f"{max(v[1] for v in roc.values()):.2f}"
json.dump(J, open("/home/claude/exp/numbers_core.json", "w"), ensure_ascii=False, indent=0, default=str)
print(json.dumps({k: v for k, v in J.items() if k not in ("T14", "T18", "T20", "T21")}, ensure_ascii=False, default=str)[:3000])
