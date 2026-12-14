"""Revision of the survival analysis on the heart failure cohort (IBMED-D-26-00895).
A) Fixed two-marker signature (as in the submission): repeated 5-fold CV with uncentred linear
   predictors (x'beta with one global standardisation, so scores from different folds share a scale),
   out-of-fold scores averaged over ten repeats, bootstrap 95% CIs, PH tests, calibration slope.
B) Fully nested signature: HyMS-PSO is re-run inside every survival training fold (no follow-up time),
   the Cox model is fitted on that fold with the subset found there, and the held-out fold is scored.
C) Age-extended model, subgroup C-indices (age, sex) and risk groups.
Output: hf_surv_rev.pkl"""
import os, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index
from data import DATASETS, Preprocessor
from optim2 import relevance_scores
from optim3 import KNNEval2, smote_safe
from run_v2 import run_hyms, HYMS_KW, P

warnings.filterwarnings("ignore")
X, y = DATASETS["HF"]()
T_ = X["time"].values.astype(float); E_ = np.asarray(y).astype(int)
Xc = X.drop(columns=["time"])
names = list(Xc.columns)
binary = [c for c in names if set(np.unique(Xc[c])) <= {0, 1}]
cont = [c for c in names if c not in binary]
Z = Xc.copy().astype(float)
Z[cont] = (Z[cont] - Z[cont].mean()) / Z[cont].std()
df = Z.copy(); df["T"] = T_; df["E"] = E_
SIG = ["ejection_fraction", "serum_creatinine"]
H = {"3 months": 90, "6 months": 180}
REPS = 10


def cox(cols, idx):
    return CoxPHFitter().fit(df.iloc[idx][cols + ["T", "E"]], "T", "E")


def lp_of(m, cols, idx):
    return df.iloc[idx][cols].values @ m.params_[cols].values


def td_auc(score, t):
    case = (T_ <= t) & (E_ == 1); ctrl = T_ > t; keep = case | ctrl
    return roc_auc_score(case[keep].astype(int), score[keep])


def cv_fixed(cols):
    lps, cis, surv = [], [], {h: np.zeros((REPS, len(df))) for h in H}
    for rep in range(REPS):
        lp = np.zeros(len(df))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(df, E_):
            m = cox(cols, tr)
            lp[te] = lp_of(m, cols, te)
            sf = m.predict_survival_function(df.iloc[te][cols], times=list(H.values()))
            for h, t in H.items():
                surv[h][rep, te] = sf.loc[t].values
        lps.append(lp); cis.append(concordance_index(T_, -lp, E_))
    return np.array(lps), np.array(cis), {h: v.mean(0) for h, v in surv.items()}


def boot_ci(fn, B=1000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    n = len(df)
    for _ in range(B):
        i = rng.integers(0, n, n)
        try:
            vals.append(fn(i))
        except ValueError:
            pass
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarise(lps, cis, surv, label):
    lpm = lps.mean(0)
    out = dict(label=label, ci_rep_mean=float(cis.mean()), ci_rep_sd=float(cis.std()),
               ci_avg=float(concordance_index(T_, -lpm, E_)))
    out["ci_avg_ci"] = boot_ci(lambda i: concordance_index(T_[i], -lpm[i], E_[i]))
    for h, t in H.items():
        s = 1 - surv[h]
        out[f"auc_{h}"] = float(td_auc(s, t))
        def f(i, s=s, t=t):
            case = (T_[i] <= t) & (E_[i] == 1); ctrl = T_[i] > t; k = case | ctrl
            return roc_auc_score(case[k].astype(int), s[i][k])
        out[f"auc_{h}_ci"] = boot_ci(f)
        # calibration: quintiles of predicted survival vs Kaplan-Meier
        q = pd.qcut(surv[h], 5, labels=False, duplicates="drop"); pts = []
        for g in np.unique(q):
            idx = q == g
            k = KaplanMeierFitter().fit(T_[idx], E_[idx])
            pts.append((float(surv[h][idx].mean()), float(k.predict(t))))
        pts = np.array(pts)
        km_all = float(KaplanMeierFitter().fit(T_, E_).predict(t))
        out[f"cal_{h}"] = dict(pts=pts, mean_abs=float(np.abs(pts[:, 0] - pts[:, 1]).mean()),
                               max_abs=float(np.abs(pts[:, 0] - pts[:, 1]).max()),
                               mean_pred=float(surv[h].mean()), km=km_all)
    # calibration slope of the out-of-fold linear predictor
    m = CoxPHFitter().fit(pd.DataFrame(dict(lp=lpm, T=T_, E=E_)), "T", "E")
    s = m.summary.loc["lp"]
    out["cal_slope"] = (float(s["coef"]), float(s["coef lower 95%"]), float(s["coef upper 95%"]))
    # risk groups at the median of the averaged out-of-fold score
    grp = (lpm > np.median(lpm)).astype(int)
    lr = logrank_test(T_[grp == 1], T_[grp == 0], E_[grp == 1], E_[grp == 0])
    hs = CoxPHFitter().fit(pd.DataFrame(dict(G=grp, T=T_, E=E_)), "T", "E").summary.loc["G"]
    out["groups"] = dict(n_high=int(grp.sum()), d_high=int(E_[grp == 1].sum()), n_low=int((1 - grp).sum()),
                         d_low=int(E_[grp == 0].sum()), logrank=float(lr.test_statistic), p=float(lr.p_value),
                         hr=(float(hs["exp(coef)"]), float(hs["exp(coef) lower 95%"]), float(hs["exp(coef) upper 95%"])))
    out["lpm"] = lpm
    return out


res = {}
# ---------------- A) fixed signature, full model, age-extended model
for label, cols in [("sig", SIG), ("all", names), ("sig_age", SIG + ["age"])]:
    lps, cis, surv = cv_fixed(cols)
    res[label] = summarise(lps, cis, surv, label)
    full = CoxPHFitter().fit(df[cols + ["T", "E"]], "T", "E")
    ph = proportional_hazard_test(full, df[cols + ["T", "E"]], time_transform="rank")
    res[label]["ph"] = ph.summary[["test_statistic", "p"]]
    res[label]["apparent_ci"] = float(full.concordance_index_)
    res[label]["summary"] = full.summary
    res[label]["aic"] = float(full.AIC_partial_)
    print(label, round(res[label]["ci_avg"], 3), res[label]["ci_avg_ci"], flush=True)

# ---------------- B) nested selection inside each survival training fold
lps, cis, sel = [], [], []
surv = {h: np.zeros((REPS, len(df))) for h in H}
for rep in range(REPS):
    lp = np.zeros(len(df))
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(df, E_)):
        seed = 100 * rep + k + 1
        Xtr = Xc.iloc[tr]; ytr = E_[tr]
        pp = Preprocessor().fit(Xtr); A = pp.transform(Xtr)
        ev = KNNEval2(A, ytr, repeats=2, seed=seed); ev_ind = KNNEval2(A, ytr, repeats=2, seed=seed + 5000)
        X0 = np.random.default_rng(1000 + seed).random((P, A.shape[1])) >= 0.5
        rel = relevance_scores(A, ytr, seed)
        r = run_hyms(ev, ev_ind, A.shape[1], X0, rel, seed * 31 + 9, **HYMS_KW)
        cols = [names[j] for j in np.flatnonzero(r["mask"])]
        sel.append(r["mask"])
        m = cox(cols, tr)
        lp[te] = lp_of(m, cols, te)
        sf = m.predict_survival_function(df.iloc[te][cols], times=list(H.values()))
        for h, t in H.items():
            surv[h][rep, te] = sf.loc[t].values
    lps.append(lp); cis.append(concordance_index(T_, -lp, E_))
    print("nested rep", rep, round(cis[-1], 3), flush=True)
res["nested"] = summarise(np.array(lps), np.array(cis), {h: v.mean(0) for h, v in surv.items()}, "nested")
res["nested"]["sel_freq"] = pd.Series(np.mean(sel, 0), index=names).sort_values(ascending=False)
res["nested"]["n_subsets"] = pd.Series([tuple(np.flatnonzero(m)) for m in sel]).value_counts().head(5)

# ---------------- C) subgroups of the fixed-signature score
lpm = res["sig"]["lpm"]
sub = {}
age = Xc["age"].values; sex = Xc["sex"].values
for nm, idx in [("age < 65", age < 65), ("age >= 65", age >= 65), ("female", sex == 0), ("male", sex == 1)]:
    sub[nm] = dict(n=int(idx.sum()), d=int(E_[idx].sum()), ci=float(concordance_index(T_[idx], -lpm[idx], E_[idx])))
res["subgroups"] = sub
res["follow"] = dict(median=float(np.median(T_)), max=float(T_.max()), beyond270=int((T_ > 270).sum()))
pickle.dump(res, open("/home/claude/exp/hf_surv_rev.pkl", "wb"))
print("saved")
