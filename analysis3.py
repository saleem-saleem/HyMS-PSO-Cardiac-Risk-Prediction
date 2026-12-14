"""Aggregation and statistics for the final protocol (results_v2)."""
import pickle, os
import numpy as np
import pandas as pd
from scipy import stats
from stats_utils import cliffs_delta, wilcoxon_p, ttest_p, holm, delta_mag
from data import DATASETS, FULLNAME, feature_types
from data2 import CONF, CONF_NAME

OUT = "/home/claude/exp/results_v2"
DEV = ["UHD", "HF", "MI", "SPT", "SPTF", "STL"]
CONFS = list(CONF.keys())
MT = ["MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8", "HYMS"]
MLBL = {"MT1": "BPSO", "MT2": "MBPSO", "MT3": "IDE-PSO", "MT4": "NPSO", "MT5": "MCPSO", "MT6": "GA", "MT7": "SCA",
        "MT8": "ABC", "HYMS": "HyMS-PSO"}
CLFS = ["SVM", "KNN", "DT", "RF"]
BASE = ["LR", "NB", "KNN", "SVM", "DT", "RF", "XGB", "MLP"]
FILT = ["MI-Filter", "LASSO", "RFE-RF"]
ABL = ["H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]
MET = ["Acc", "Prec", "Rec", "Spec", "F1", "AUC", "MCC", "Kappa", "BAcc"]
PCT = ["Acc", "Prec", "Rec", "Spec", "F1", "AUC", "BAcc"]
Q05 = {9: 3.102, 10: 3.164}
P_ = "HYMS"


def load(dss):
    R = {}
    for d in dss:
        R[d] = {}
        for r in range(1, 11):
            p = f"{OUT}/{d}_r{r}.pkl"
            if os.path.exists(p):
                R[d][r] = pickle.load(open(p, "rb"))
    return R


def long_table(R):
    rows = []
    for d, runs in R.items():
        for r, res in runs.items():
            D = res["D"]
            binary = len(np.unique(res["yte"])) == 2
            def add(method, f, clf, e, nsel, fit=np.nan, t=np.nan):
                row = dict(ds=d, run=r, method=method, clf=clf, nsel=nsel, D=D, fit=fit, time=t)
                row.update({k: (100 * e[k] if k in PCT else e[k]) for k in MET})
                if binary:   # run_v2 stored the specificity of class 0 (= sensitivity); recover it from BAcc
                    row["Spec"] = 2 * row["BAcc"] - row["Rec"]
                rows.append(row)
            for m in MT:
                f = res["fs"][m]
                for c in CLFS:
                    add(m, f, c, f["eval"][c], f["nsel"], f["fit"], f["time"])
            for m in ABL:
                f = res["abl"][m]
                for c in CLFS:
                    add(m, f, c, f["eval"][c], f["nsel"], f["fit"], f["time"])
            for m in FILT:
                f = res["filt"][m]
                for c in CLFS:
                    add(m, f, c, f["eval"][c], f["nsel"])
            for c in BASE:
                add("AF", None, c, res["base"][c], D)
    return pd.DataFrame(rows)


def friedman(piv, k_methods, lower_better=False):
    ranks = piv.rank(axis=1, ascending=lower_better, method="average")
    chi2, p = stats.friedmanchisquare(*[piv[m].values for m in piv.columns])
    N, k = piv.shape
    ff = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 != 0 else np.nan
    p_ff = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (N - 1))
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    return dict(chi2=chi2, p=p, ff=ff, p_ff=p_ff, N=N, k=k, cd=cd, ranks=ranks.mean().to_dict())


def pair_tests(L, dss, metric="BAcc"):
    out = []
    F = L[L.method.isin(MT)]
    for d in dss:
        a = F[(F.ds == d) & (F.method == P_)].sort_values(["clf", "run"])[metric].values
        tmp = []
        for m in MT[:-1]:
            b = F[(F.ds == d) & (F.method == m)].sort_values(["clf", "run"])[metric].values
            tmp.append(dict(ds=d, method=m, diff=float(np.mean(a - b)), p_t=ttest_p(a, b), p_w=wilcoxon_p(a, b),
                            delta=float(cliffs_delta(a, b)), win=int((a > b + 1e-9).sum()),
                            tie=int((np.abs(a - b) <= 1e-9).sum()), loss=int((a < b - 1e-9).sum())))
        adj = holm([t["p_w"] for t in tmp])
        for t, pa in zip(tmp, adj):
            t["p_w_holm"] = float(pa); out.append(t)
    return pd.DataFrame(out)


def fit_tests(L, dss):
    F = L[L.method.isin(MT) & (L.clf == "SVM")]           # one row per search
    out = []
    for d in dss:
        a = F[(F.ds == d) & (F.method == P_)].sort_values("run").fit.values
        for m in MT[:-1]:
            b = F[(F.ds == d) & (F.method == m)].sort_values("run").fit.values
            out.append(dict(ds=d, method=m, diff=float(np.mean(a - b)), p_w=wilcoxon_p(a, b)))
    return pd.DataFrame(out)


def summarise(dss, tag):
    R = load(dss)
    dss = [d for d in dss if len(R[d]) == 10]
    L = long_table({d: R[d] for d in dss})
    F = L[L.method.isin(MT)]
    S = dict(tag=tag, DS=dss, L=L, MT=MT, MLBL=MLBL, CLFS=CLFS)
    S["acc"] = F.groupby(["ds", "clf", "method"])[["Acc", "BAcc", "MCC"]].agg(["mean", "std"]).reset_index()
    srch = F[F.clf == "SVM"]
    S["nsel"] = srch.groupby(["ds", "method"]).nsel.agg(["mean", "std"]).reset_index()
    S["fit"] = srch.groupby(["ds", "method"]).fit.agg(["mean", "std"]).reset_index()
    S["time"] = srch.groupby(["ds", "method"]).time.mean().reset_index()
    pb = F.groupby(["ds", "clf", "method"]).BAcc.mean().unstack()[MT]
    pa = F.groupby(["ds", "clf", "method"]).Acc.mean().unstack()[MT]
    S["fr_bacc"] = friedman(pb, len(MT))
    S["fr_acc"] = friedman(pa, len(MT))
    pf = srch.pivot_table(index=["ds", "run"], columns="method", values="fit")[MT]
    S["fr_fit"] = friedman(pf, len(MT))
    pn = srch.pivot_table(index=["ds", "run"], columns="method", values="nsel")[MT]
    S["fr_nsel"] = friedman(pn, len(MT), lower_better=True)
    # search quality of HyMS-PSO measured before elite re-scoring (H5 = same search without C5)
    h5 = L[(L.method == "H5_no_C5") & (L.clf == "SVM")].set_index(["ds", "run"]).fit
    pf_s = pf.copy(); pf_s[P_] = h5.reindex(pf_s.index).values
    S["fr_fit_s"] = friedman(pf_s, len(MT))
    S["fit_s"] = pf_s.groupby(level=0).agg(["mean", "std"])
    S["ftests_s"] = pd.DataFrame([dict(ds=d, method=m, diff=float((pf_s.loc[d, P_] - pf_s.loc[d, m]).mean()),
                                       p_w=wilcoxon_p(pf_s.loc[d, P_].values, pf_s.loc[d, m].values))
                                  for d in dss for m in MT[:-1]])
    S["tests"] = pair_tests(L, dss, "BAcc")
    S["tests_acc"] = pair_tests(L, dss, "Acc")
    S["ftests"] = fit_tests(L, dss)
    # versus all-feature models (same classifier) and filters
    comp = []
    for d in dss:
        for c in CLFS:
            a = L[(L.ds == d) & (L.method == P_) & (L.clf == c)].sort_values("run")
            b = L[(L.ds == d) & (L.method == "AF") & (L.clf == c)].sort_values("run")
            comp.append(dict(ds=d, clf=c, m=a.BAcc.mean(), af=b.BAcc.mean(), m_acc=a.Acc.mean(), af_acc=b.Acc.mean(),
                             m_auc=a.AUC.mean(), af_auc=b.AUC.mean(), m_mcc=a.MCC.mean(), af_mcc=b.MCC.mean(),
                             p=wilcoxon_p(a.BAcc.values, b.BAcc.values), delta=cliffs_delta(a.BAcc.values, b.BAcc.values)))
    S["vs_af"] = pd.DataFrame(comp)
    S["af"] = L[L.method == "AF"].groupby(["ds", "clf"])[MET].mean().reset_index()
    S["filt"] = L[L.method.isin(FILT)].groupby(["ds", "method"])[["BAcc", "Acc", "nsel"]].mean().reset_index()
    # profile of HyMS with best classifier (by BAcc)
    h = F[F.method == P_]
    bc = h.groupby(["ds", "clf"]).BAcc.mean().reset_index().sort_values("BAcc").groupby("ds").tail(1)
    S["bestclf"] = dict(zip(bc.ds, bc.clf))
    S["profile"] = [dict(ds=d, clf=S["bestclf"][d], **{k: (h[(h.ds == d) & (h.clf == S["bestclf"][d])][k].mean(),
                                                           h[(h.ds == d) & (h.clf == S["bestclf"][d])][k].std()) for k in MET})
                    for d in dss]
    # ablation
    ab = []
    for d in dss:
        full = L[(L.ds == d) & (L.method == P_)].sort_values(["clf", "run"])
        for a_ in ABL:
            x = L[(L.ds == d) & (L.method == a_)].sort_values(["clf", "run"])
            ab.append(dict(ds=d, cfg=a_, fit=x[x.clf == "SVM"].fit.mean(), nsel=x[x.clf == "SVM"].nsel.mean(),
                           BAcc=x.BAcc.mean(), d_bacc=(full.BAcc.values - x.BAcc.values).mean(),
                           p=wilcoxon_p(full.BAcc.values, x.BAcc.values)))
        ab.append(dict(ds=d, cfg="Full", fit=full[full.clf == "SVM"].fit.mean(), nsel=full[full.clf == "SVM"].nsel.mean(),
                       BAcc=full.BAcc.mean(), d_bacc=0.0, p=1.0))
    S["abl"] = pd.DataFrame(ab)
    # convergence and selection frequency, ROC scores
    S["conv"] = {d: {m: np.mean([R[d][r]["fs"][m]["curve"][:100] for r in R[d]], 0) for m in MT} for d in dss}
    S["freq"] = {d: pd.Series(np.mean([R[d][r]["fs"][P_]["mask"] for r in R[d]], 0), index=R[d][1]["names"]).sort_values(ascending=False)
                 for d in dss}
    S["roc"] = {d: [(R[d][r]["yte"], R[d][r]["fs"][P_]["eval"][S["bestclf"][d]].get("scores"),
                     R[d][r]["base"][S["bestclf"][d]].get("scores")) for r in R[d]] for d in dss}
    # dataset summary
    ds_rows = []
    for d in dss:
        X, y = (DATASETS[d] if d in DATASETS else CONF[d])()
        cnt = np.bincount(y)
        ds_rows.append(dict(ds=d, name=FULLNAME.get(d, CONF_NAME.get(d, d)), n=len(y), D=X.shape[1], C=len(cnt),
                            ir=cnt.max() / cnt.min(), miss=100 * X.isna().values.mean(), counts=cnt))
    S["dsum"] = pd.DataFrame(ds_rows)
    return S


if __name__ == "__main__":
    import sys
    for dss, tag in [(DEV, "dev"), (CONFS, "conf")]:
        S = summarise(dss, tag)
        pickle.dump(S, open(f"/home/claude/exp/stats3_{tag}.pkl", "wb"))
        print(tag, S["DS"], "fr_bacc p=%.3f rankH=%.2f" % (S["fr_bacc"]["p"], S["fr_bacc"]["ranks"][P_]),
              "fr_fit rankH=%.2f" % S["fr_fit"]["ranks"][P_])
    S = summarise(DEV + CONFS, "all")
    pickle.dump(S, open("/home/claude/exp/stats3_all.pkl", "wb"))
    print("all", len(S["DS"]), "fr_bacc p=%.3f" % S["fr_bacc"]["p"], {m: round(v, 2) for m, v in S["fr_bacc"]["ranks"].items()})
