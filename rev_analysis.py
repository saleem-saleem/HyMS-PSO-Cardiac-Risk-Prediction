"""Statistics for the revision. Unit of analysis = dataset (17 datasets) for omnibus and pairwise tests;
Nadeau-Bengio corrected resampled t-test per dataset on split-level values (classifiers averaged).
ƊHF enters every pooled analysis WITHOUT the follow-up time (HFNT).
Datasets whose per-split records are not re-run use the published dataset means."""
import os, pickle, json, warnings
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.anova import AnovaRM

warnings.filterwarnings("ignore")
RES = "/home/claude/exp/results_rev"
OUT = "/home/claude/exp/rev_stats.pkl"
MT = ["MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8", "HYMS"]
LAB = dict(MT1="BPSO", MT2="MBPSO", MT3="IDE-PSO", MT4="NPSO", MT5="MCPSO", MT6="GA", MT7="SCA", MT8="ABC", HYMS="HyMS-PSO")
DEV = ["UHD", "HFNT", "MI", "SPT", "SPTF", "STL"]
CONF = ["SAH", "SON", "ION", "WDBC", "HEP", "WINE", "VEH", "DERM", "COLON", "LEUK", "PROS"]
DS = DEV + CONF
DIM = dict(UHD=13, HFNT=11, HF=12, MI=111, SPT=22, SPTF=44, STL=13, SAH=9, SON=60, ION=34, WDBC=30, HEP=19, WINE=13,
           VEH=18, DERM=34, COLON=2000, LEUK=7129, PROS=12600, MIA=102)
CLFS = ["SVM", "KNN", "DT", "RF"]
# ---- published dataset means (submission Table 14; earlier result tables for fitness and size)
PUB = {
 "MI": dict(bacc=[66.12, 66.01, 66.53, 66.37, 65.39, 66.41, 65.54, 66.81, 67.05],
            fit=[0.7145, 0.7149, 0.7113, 0.7099, 0.7114, 0.7615, 0.7096, 0.7668, 0.7603],
            size=[49.9, 51.0, 50.9, 48.2, 49.1, 36.2, 51.4, 35.6, 27.5]),
 "COLON": dict(bacc=[77.62, 77.04, 76.24, 76.37, 74.87, 77.23, 75.79, 78.07, 77.50],
               fit=[0.7705, 0.7734, 0.7653, 0.7647, 0.7693, 0.8012, 0.7652, 0.8190, 0.8370],
               size=[966.3, 973.1, 967.4, 982.9, 976.0, 768.2, 988.3, 725.2, 572.3]),
 "LEUK": dict(bacc=[86.79, 86.74, 85.94, 86.36, 86.21, 86.96, 84.84, 87.86, 88.01],
              fit=[0.8135, 0.8113, 0.8116, 0.8108, 0.8134, 0.8203, 0.8126, 0.8439, 0.8974],
              size=[3509.0, 3526.2, 3495.2, 3507.4, 3473.4, 3127.6, 3524.8, 2950.5, 1793.3]),
 "PROS": dict(bacc=[85.99, 85.07, 85.20, 85.35, 84.61, 86.30, 87.19, 85.97, 86.43],
              fit=[0.8204, 0.8193, 0.8195, 0.8176, 0.8189, 0.8260, 0.8150, 0.8377, 0.8672],
              size=[6211.8, 6179.7, 6240.3, 6236.5, 6225.7, 5740.6, 6246.3, 5466.5, 3280.6]),
}
NTE = {}   # test fraction / train fraction for Nadeau-Bengio: 0.3/0.7 for every dataset
RHO = 0.3 / 0.7


def load(ds):
    out = []
    for r in range(1, 11):
        p = f"{RES}/{ds}_r{r}.pkl"
        if os.path.exists(p):
            out.append(pickle.load(open(p, "rb")))
    return out if len(out) == 10 else None


def mb(e):
    return float(np.mean([e[c]["BAcc"] for c in CLFS]))


def nogueira(M):
    M = np.asarray(M, float); m, d = M.shape
    kbar = M.sum(1).mean()
    if kbar in (0, d):
        return 1.0
    return 1 - M.var(0, ddof=1).mean() / ((kbar / d) * (1 - kbar / d))


def nb_test(d):
    """Nadeau & Bengio (2003) corrected resampled t-test on J split-level differences."""
    d = np.asarray(d, float); J = len(d)
    v = d.var(ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / J + RHO) * v)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


rows, runrows, nb, stab = [], [], [], []
src = {}
for ds in DS + ["HF", "MIA"]:
    R = load(ds)
    if R is None:
        if ds in PUB:
            src[ds] = "published"
            for k, m in enumerate(MT):
                rows.append(dict(ds=ds, method=m, bacc=PUB[ds]["bacc"][k], fit=PUB[ds]["fit"][k], size=PUB[ds]["size"][k]))
        continue
    src[ds] = "rerun"
    for m in MT:
        b = [mb(r["fs"][m]["eval"]) * 100 for r in R]
        fitv = [float(r["fs"][m]["curve"][-1]) if m == "HYMS" else r["fs"][m]["fit"] for r in R]   # HyMS: best search fitness before C5
        rows.append(dict(ds=ds, method=m, bacc=np.mean(b), fit=np.mean(fitv),
                         size=np.mean([r["fs"][m]["nsel"] for r in R]), bacc_sd=np.std(b, ddof=1)))
        for r in R:
            runrows.append(dict(ds=ds, method=m, run=r["run"], bacc=mb(r["fs"][m]["eval"]) * 100,
                                fit=float(r["fs"][m]["curve"][-1]) if m == "HYMS" else r["fs"][m]["fit"], size=r["fs"][m]["nsel"]))
        stab.append(dict(ds=ds, method=m, stab=nogueira([r["fs"][m]["mask"] for r in R])))
    hy = np.array([mb(r["fs"]["HYMS"]["eval"]) for r in R]) * 100
    ps = []
    for m in MT[:-1]:
        c = np.array([mb(r["fs"][m]["eval"]) for r in R]) * 100
        t, p = nb_test(hy - c)
        ps.append(p)
        nb.append(dict(ds=ds, comp=m, diff=float((hy - c).mean()), t=t, p=p))
    adj = multipletests(ps, method="holm")[1]
    for i, a in enumerate(adj):
        nb[-8 + i]["p_holm"] = float(a)
T = pd.DataFrame(rows); RUNS = pd.DataFrame(runrows); NB = pd.DataFrame(nb); STAB = pd.DataFrame(stab)
T["rel"] = T.apply(lambda r: r["size"] / DIM[r["ds"]], axis=1)


def wide(col, dss=DS):
    return T[T.ds.isin(dss)].pivot(index="ds", columns="method", values=col).loc[dss, MT]


def friedman(Wd, higher=True):
    X = Wd.values if higher else -Wd.values
    N, k = X.shape
    ranks = np.array([stats.rankdata(-row) for row in X])
    chi2, p = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
    F = (N - 1) * chi2 / (N * (k - 1) - chi2) if N * (k - 1) - chi2 > 0 else np.inf
    pF = float(stats.f.sf(F, k - 1, (k - 1) * (N - 1)))
    qa = {9: 3.102}[k]
    cd = qa * np.sqrt(k * (k + 1) / (6 * N))
    return dict(chi2=float(chi2), p=float(p), F=float(F), pF=pF, N=N, k=k, cd=float(cd),
                ranks=pd.Series(ranks.mean(0), index=MT), rank_mat=pd.DataFrame(ranks, index=Wd.index, columns=MT))


def rm_anova(Wd):
    L = Wd.reset_index().melt(id_vars="ds", var_name="method", value_name="y")
    a = AnovaRM(L, "y", "ds", within=["method"]).fit().anova_table
    F, df1, df2, p = a.iloc[0]["F Value"], a.iloc[0]["Num DF"], a.iloc[0]["Den DF"], a.iloc[0]["Pr > F"]
    return dict(F=float(F), df1=float(df1), df2=float(df2), p=float(p), eta=float(F * df1 / (F * df1 + df2)))


def pairwise(Wd, higher=True):
    out = []
    for m in MT[:-1]:
        d = (Wd["HYMS"] - Wd[m]).values
        if not higher:
            d = -d
        nz = d[np.abs(d) > 1e-9]
        if len(nz) == 0:
            W, p, rb = 0, 1.0, 0.0
        else:
            res = stats.wilcoxon(nz)
            rk = stats.rankdata(np.abs(nz))
            wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
            W, p, rb = float(res.statistic), float(res.pvalue), float((wp - wm) / (wp + wm))
        se = d.std(ddof=1) / np.sqrt(len(d))
        tq = stats.t.ppf(0.975, len(d) - 1)
        out.append(dict(comp=m, mean=float(d.mean()), lo=float(d.mean() - tq * se), hi=float(d.mean() + tq * se),
                        higher=int((d > 1e-9).sum()), lower=int((d < -1e-9).sum()), ties=int((np.abs(d) <= 1e-9).sum()),
                        W=W, p=p, rb=rb))
    P = pd.DataFrame(out)
    P["p_holm"] = multipletests(P.p, method="holm")[1]
    return P


S = {}
for col, hi in [("bacc", True), ("fit", True), ("rel", False)]:
    for nm, dss in [("all", DS), ("dev", DEV), ("conf", CONF)]:
        Wd = wide(col, dss)
        S[f"fr_{col}_{nm}"] = friedman(Wd, hi)
        if nm == "all":
            S[f"rm_{col}"] = rm_anova(Wd)
            S[f"pw_{col}"] = pairwise(Wd, hi)
        S[f"mean_{col}_{nm}"] = Wd.mean()
S.update(T=T, RUNS=RUNS, NB=NB, STAB=STAB, src=src)
pickle.dump(S, open(OUT, "wb"))
print("sources:", src)
print("BAcc ranks all:", S["fr_bacc_all"]["ranks"].round(2).to_dict(), "CD", round(S["fr_bacc_all"]["cd"], 3),
      "chi2", round(S["fr_bacc_all"]["chi2"], 2), "p", S["fr_bacc_all"]["p"], "FID p", S["fr_bacc_all"]["pF"])
print("means all:", S["mean_bacc_all"].round(2).to_dict())
print(S["pw_bacc"].round(4).to_string())
