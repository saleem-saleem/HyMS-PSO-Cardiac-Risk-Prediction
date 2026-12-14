"""SHAP for HFNT, pooled confusion matrix (HFNT, best classifier), model parameters HF vs HFNT,
evaluations to the final best subset (HF vs HFNT). Output: rev_misc.pkl"""
import os, pickle, warnings
import numpy as np, pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import run_v2 as R
import rev_run as V


def n_params(clf, name, k):
    if name == "SVM":
        return int(clf.support_vectors_.size + clf.dual_coef_.size + np.size(clf.intercept_))
    if name == "KNN":
        return int(clf._fit_X.size)
    if name == "DT":
        return int(clf.tree_.node_count * 2)
    if name == "RF":
        return int(sum(e.tree_.node_count for e in clf.estimators_) * 2)

warnings.filterwarnings("ignore")
RES = "/home/claude/exp/results_rev"
CLFS = ["SVM", "KNN", "DT", "RF"]
MT = ["MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8", "HYMS"]
out = {}
Rr = {ds: [pickle.load(open(f"{RES}/{ds}_r{r}.pkl", "rb")) for r in range(1, 11)] for ds in ["HFNT", "HF"]}
# SHAP (representative run = median RF test BAcc of HyMS-PSO)
rf_b = sorted([(r["fs"]["HYMS"]["eval"]["RF"]["BAcc"], r["run"]) for r in Rr["HFNT"]])
run = rf_b[len(rf_b) // 2][1]
r0 = [r for r in Rr["HFNT"] if r["run"] == run][0]
A, ytr, As, ys, B, yte, names, _, _ = V.prepare("HFNT", run)
names = np.array(names)
sh = {}
for tag, m in [("hy", r0["fs"]["HYMS"]["mask"]), ("af", np.ones(len(names), bool))]:
    rf = RandomForestClassifier(n_estimators=100, random_state=run, n_jobs=1).fit(As[:, m], ys)
    sv = shap.TreeExplainer(rf).shap_values(B[:, m])
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    imp = pd.Series(np.abs(sv).mean(0), index=names[m]).sort_values(ascending=False)
    sh[tag] = dict(imp=imp, bacc=float(balanced_accuracy_score(yte, rf.predict(B[:, m]))))
freq = pd.Series(np.mean([r["fs"]["HYMS"]["mask"] for r in Rr["HFNT"]], 0), index=names)
k = min(5, len(sh["hy"]["imp"]))
out["shap"] = dict(run=run, imp_hy=sh["hy"]["imp"], imp_af=sh["af"]["imp"], k=k,
                   overlap=len(set(sh["hy"]["imp"].index[:k]) & set(sh["af"]["imp"].index[:k])),
                   n80=int((freq >= 0.8).sum()), freq=freq.sort_values(ascending=False), nsel=int(r0["fs"]["HYMS"]["mask"].sum()))
# pooled confusion matrix, best classifier (SVM by mean test BAcc)
best = max(CLFS, key=lambda c: np.mean([r["fs"]["HYMS"]["eval"][c]["BAcc"] for r in Rr["HFNT"]]))
cm = sum(confusion_matrix(r["yte"], r["fs"]["HYMS"]["pred"][best], labels=[0, 1]) for r in Rr["HFNT"])
out["cm"] = dict(best=best, cm=cm)
# model parameters HF vs HFNT
par = []
for ds in ["HF", "HFNT"]:
    for r in Rr[ds]:
        A, ytr, As, ys, B, yte, names2, _, _ = V.prepare(ds, r["run"])
        for tag, m in [("HYMS", r["fs"]["HYMS"]["mask"]), ("ALLF", np.ones(A.shape[1], bool))]:
            for c in CLFS:
                clf = R.make_clf(c, r["run"], False).fit(As[:, m], ys)
                par.append(dict(ds=ds, set=tag, clf=c, params=n_params(clf, c, m.sum())))
out["params"] = pd.DataFrame(par).groupby(["ds", "set", "clf"]).params.mean().unstack(["set"])
# evaluations to the final best subset
ev = []
for ds in ["HF", "HFNT"]:
    for m in MT:
        for r in Rr[ds]:
            c = np.asarray(r["fs"][m]["curve"], float)
            kk = int(np.argmax(c >= c[-1] - 1e-9)) + 1
            ev.append(dict(ds=ds, m=m, evals=kk * 40 + 40))
out["ev2b"] = pd.DataFrame(ev).groupby(["ds", "m"]).evals.mean().unstack("m")
pickle.dump(out, open("/home/claude/exp/rev_misc.pkl", "wb"))
print(out["shap"]["imp_hy"].round(4).to_dict(), out["shap"]["imp_af"].head(5).round(4).to_dict(), "overlap", out["shap"]["overlap"],
      "n80", out["shap"]["n80"], "run", run, "nsel", out["shap"]["nsel"])
print(out["shap"]["freq"].round(2).to_dict())
print(out["cm"])
print(out["params"])
print(out["ev2b"].round(0))
