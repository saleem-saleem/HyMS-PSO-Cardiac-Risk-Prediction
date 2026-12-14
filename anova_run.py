"""ANOVA on the nine wrappers: repeated-measures ANOVA (blocks = dataset x classifier for BAcc,
dataset x run for fitness and subset size) and a two-way ANOVA (method x dataset) on run-level values.
Output: anova.pkl"""
import pickle, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import AnovaRM, anova_lm

warnings.filterwarnings("ignore")
S = pickle.load(open("/home/claude/exp/stats3_all.pkl", "rb"))
L, MT = S["L"], S["MT"]
F = L[L.method.isin(MT)].copy()
F["ds"] = F["ds"].astype(str); F["method"] = F["method"].astype(str); F["clf"] = F["clf"].astype(str)
out = {}

# repeated-measures ANOVA on BAcc (blocks: dataset x classifier, values averaged over runs)
b = F.groupby(["ds", "clf", "method"]).BAcc.mean().reset_index()
b["block"] = b.ds + "_" + b.clf
r = AnovaRM(b, "BAcc", "block", within=["method"]).fit().anova_table
Fv, d1, d2 = r["F Value"].iloc[0], r["Num DF"].iloc[0], r["Den DF"].iloc[0]
out["rm_bacc"] = dict(F=Fv, df1=d1, df2=d2, p=r["Pr > F"].iloc[0], eta_p=Fv * d1 / (Fv * d1 + d2))

# repeated-measures ANOVA on search fitness (before C5) and subset size (blocks: dataset x run)
fs = F[F.clf == "SVM"][["ds", "run", "method", "fit", "nsel"]].copy()
h5 = L[(L.method == "H5_no_C5") & (L.clf == "SVM")].set_index(["ds", "run"]).fit
m = fs.method == "HYMS"
fs.loc[m, "fit"] = h5.reindex(pd.MultiIndex.from_frame(fs.loc[m, ["ds", "run"]])).values
D = S["dsum"].set_index("ds").D
fs["share"] = 100 * fs.nsel / fs.ds.map(D)
fs["block"] = fs.ds + "_" + fs.run.astype(str)
for v in ["fit", "share"]:
    r = AnovaRM(fs, v, "block", within=["method"]).fit().anova_table
    Fv, d1, d2 = r["F Value"].iloc[0], r["Num DF"].iloc[0], r["Den DF"].iloc[0]
    out[f"rm_{v}"] = dict(F=Fv, df1=d1, df2=d2, p=r["Pr > F"].iloc[0], eta_p=Fv * d1 / (Fv * d1 + d2))

# two-way ANOVA on run-level BAcc: method, dataset, classifier and method x dataset
mod = smf.ols("BAcc ~ C(method) + C(ds) + C(clf) + C(method):C(ds)", data=F).fit()
tab = anova_lm(mod, typ=2)
tab["eta_p"] = tab["sum_sq"] / (tab["sum_sq"] + tab.loc["Residual", "sum_sq"])
out["twoway"] = tab

# per-dataset one-way repeated-measures ANOVA on BAcc (blocks: run x classifier)
per = []
for d in S["DS"]:
    x = F[F.ds == d].copy(); x["block"] = x.run.astype(str) + "_" + x.clf
    try:
        r = AnovaRM(x, "BAcc", "block", within=["method"]).fit().anova_table
        Fv, d1, d2 = r["F Value"].iloc[0], r["Num DF"].iloc[0], r["Den DF"].iloc[0]
        per.append(dict(ds=d, F=Fv, p=r["Pr > F"].iloc[0], eta_p=Fv * d1 / (Fv * d1 + d2)))
    except Exception as e:
        per.append(dict(ds=d, F=np.nan, p=np.nan, eta_p=np.nan))
out["per_ds"] = pd.DataFrame(per)
pickle.dump(out, open("/home/claude/exp/anova.pkl", "wb"))
for k in ["rm_bacc", "rm_fit", "rm_share"]:
    print(k, {a: round(float(b_), 4) for a, b_ in out[k].items()})
print(tab.round(4))
print(out["per_ds"].round(4))
