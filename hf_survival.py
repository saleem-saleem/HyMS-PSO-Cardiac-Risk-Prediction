"""Survival analysis on the Heart Failure dataset (follow-up time and death event).
1) HyMS-PSO is re-run without the follow-up time (it is known only in hindsight), ten splits.
2) Features chosen in >= 50% of runs form the HyMS-PSO clinical signature.
3) Univariate and multivariate Cox regression, cross-validated C-index, risk groups with Kaplan-Meier
   curves and log-rank test, time-dependent ROC and calibration at 1, 3 and 6 months, nomogram data.
Output: hf_surv.pkl"""
import os, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_curve, auc
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from data import DATASETS, Preprocessor
from optim2 import relevance_scores
from optim3 import KNNEval2, smote_safe
from run_v2 import evaluate_mask, run_hyms, HYMS_KW, P

warnings.filterwarnings("ignore")
X, y = DATASETS["HF"]()
T_ = X["time"].values.astype(float); E_ = np.asarray(y).astype(int)
Xc = X.drop(columns=["time"])
names = list(Xc.columns)

# ---------------------------------------------------------------- 1) HyMS-PSO without follow-up time
sel, perf = [], []
for run in range(1, 11):
    Xtr, Xte, ytr, yte = train_test_split(Xc, y, test_size=0.3, stratify=y, random_state=run)
    pp = Preprocessor().fit(Xtr); A, B = pp.transform(Xtr), pp.transform(Xte)
    As, ys = smote_safe(A, np.asarray(ytr), run)
    ev = KNNEval2(A, np.asarray(ytr), repeats=2, seed=run); ev_ind = KNNEval2(A, np.asarray(ytr), repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((P, A.shape[1])) >= 0.5
    rel = relevance_scores(A, np.asarray(ytr), run)
    r = run_hyms(ev, ev_ind, A.shape[1], X0, rel, run * 31 + 9, **HYMS_KW)
    sel.append(r["mask"])
    eh = evaluate_mask(r["mask"], As, ys, B, np.asarray(yte), run)
    ea = evaluate_mask(np.ones(A.shape[1], bool), As, ys, B, np.asarray(yte), run)
    for c in eh:
        perf.append(dict(run=run, clf=c, hyms=eh[c]["BAcc"], allf=ea[c]["BAcc"], hyms_auc=eh[c]["AUC"], allf_auc=ea[c]["AUC"]))
freq = pd.Series(np.mean(sel, 0), index=names).sort_values(ascending=False)
sig = list(freq[freq >= 0.5].index)
print("selection frequency (no time):\n", freq.round(2).to_dict(), "\nsignature:", sig)

# ---------------------------------------------------------------- 2) Cox data (continuous scaled per SD)
binary = [c for c in names if set(np.unique(Xc[c])) <= {0, 1}]
cont = [c for c in names if c not in binary]
Z = Xc.copy().astype(float)
sd = Z[cont].std()
Z[cont] = (Z[cont] - Z[cont].mean()) / sd
df = Z.copy(); df["T"] = T_; df["E"] = E_

uni = []
for c in names:
    m = CoxPHFitter().fit(df[[c, "T", "E"]], "T", "E")
    s = m.summary.loc[c]
    uni.append(dict(feature=c, hr=s["exp(coef)"], lo=s["exp(coef) lower 95%"], hi=s["exp(coef) upper 95%"], p=s["p"],
                    unit="per SD" if c in cont else "yes vs no", sd=float(sd[c]) if c in cont else np.nan))
uni = pd.DataFrame(uni).sort_values("p")


def fit_multi(cols):
    m = CoxPHFitter().fit(df[cols + ["T", "E"]], "T", "E")
    return m


def cv_cindex(cols, reps=10):
    vals, lp_all = [], np.zeros(len(df))
    for rep in range(reps):
        lp = np.zeros(len(df))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(df, E_):
            m = CoxPHFitter().fit(df.iloc[tr][cols + ["T", "E"]], "T", "E")
            lp[te] = m.predict_log_partial_hazard(df.iloc[te][cols]).values.ravel()
        vals.append(concordance_index(T_, -lp, E_))
        if rep == 0:
            lp_all = lp
    return float(np.mean(vals)), float(np.std(vals)), lp_all


multi_sig = fit_multi(sig)
multi_all = fit_multi(names)
ci_sig = cv_cindex(sig); ci_all = cv_cindex(names)
# likelihood ratio test of the signature model against the null
lr_sig = multi_sig.log_likelihood_ratio_test()
print("C-index CV signature %.3f +/- %.3f; all %.3f +/- %.3f" % (ci_sig[0], ci_sig[1], ci_all[0], ci_all[1]))

# ---------------------------------------------------------------- 3) risk groups from cross-validated risk
lp = ci_sig[2]
grp = (lp > np.median(lp)).astype(int)
lr = logrank_test(T_[grp == 1], T_[grp == 0], E_[grp == 1], E_[grp == 0])
km = {}
for g, lab in [(0, "Low risk"), (1, "High risk")]:
    k = KaplanMeierFitter().fit(T_[grp == g], E_[grp == g], label=lab)
    km[lab] = dict(t=k.survival_function_.index.values, s=k.survival_function_.values.ravel(),
                   lo=k.confidence_interval_.values[:, 0], hi=k.confidence_interval_.values[:, 1],
                   n=int((grp == g).sum()), d=int(E_[grp == g].sum()),
                   at_risk={tt: int((T_[grp == g] >= tt).sum()) for tt in [0, 50, 100, 150, 200, 250]})
hr_grp = CoxPHFitter().fit(pd.DataFrame(dict(G=grp, T=T_, E=E_)), "T", "E").summary.loc["G"]

# ---------------------------------------------------------------- 4) time-dependent ROC and calibration (CV)
H = {"1 month": 30, "3 months": 90, "6 months": 180}
troc, calib = {}, {}
surv_pred = {h: np.zeros(len(df)) for h in H}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(df, E_):
    m = CoxPHFitter().fit(df.iloc[tr][sig + ["T", "E"]], "T", "E")
    sf = m.predict_survival_function(df.iloc[te][sig], times=list(H.values()))
    for h, t in H.items():
        surv_pred[h][te] = sf.loc[t].values
for h, t in H.items():
    case = (T_ <= t) & (E_ == 1); ctrl = T_ > t
    keep = case | ctrl
    score = 1 - surv_pred[h]
    fpr, tpr, _ = roc_curve(case[keep].astype(int), score[keep])
    troc[h] = dict(fpr=fpr, tpr=tpr, auc=auc(fpr, tpr), cases=int(case.sum()), controls=int(ctrl.sum()))
    q = pd.qcut(surv_pred[h], 5, labels=False, duplicates="drop")
    pts = []
    for g in np.unique(q):
        idx = q == g
        k = KaplanMeierFitter().fit(T_[idx], E_[idx])
        obs = float(k.predict(t)); ci = k.confidence_interval_
        lo_ = float(np.interp(t, ci.index.values, ci.values[:, 0])); hi_ = float(np.interp(t, ci.index.values, ci.values[:, 1]))
        pts.append(dict(pred=float(surv_pred[h][idx].mean()), obs=obs, lo=lo_, hi=hi_, n=int(idx.sum())))
    calib[h] = pd.DataFrame(pts)

# ---------------------------------------------------------------- 5) nomogram data (multivariate signature model)
coef = multi_sig.params_
raw = Xc[sig].astype(float)
ranges = {c: (raw[c].quantile(0.01), raw[c].quantile(0.99)) if c in cont else (0, 1) for c in sig}
base_surv = multi_sig.baseline_survival_
nomo = dict(coef=coef.to_dict(), cont=cont, sd=sd.to_dict(), mean=Xc[cont].mean().to_dict(), ranges=ranges,
            base={h: float(np.interp(t, base_surv.index.values, base_surv.values.ravel())) for h, t in H.items() if h != "1 month"})

pickle.dump(dict(freq=freq, sig=sig, perf=pd.DataFrame(perf), uni=uni, multi_sig=multi_sig.summary, multi_all=multi_all.summary,
                 ci_sig=ci_sig[:2], ci_all=ci_all[:2], app_ci_sig=multi_sig.concordance_index_,
                 app_ci_all=multi_all.concordance_index_, aic_sig=multi_sig.AIC_partial_, aic_all=multi_all.AIC_partial_,
                 lr_sig=(lr_sig.test_statistic, lr_sig.p_value, lr_sig.degrees_freedom), km=km,
                 logrank=(lr.test_statistic, lr.p_value), hr_grp=hr_grp, troc=troc, calib=calib, nomo=nomo,
                 n=len(df), events=int(E_.sum()), tmax=float(T_.max()), tmed=float(np.median(T_))),
            open("/home/claude/exp/hf_surv.pkl", "wb"))
print("logrank chi2 %.2f p=%.2g" % lr_tuple if (lr_tuple := (lr.test_statistic, lr.p_value)) else "")
print({h: round(v["auc"], 3) for h, v in troc.items()})
print(multi_sig.summary[["exp(coef)", "p"]])
