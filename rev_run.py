"""Revision runs (IBMED-D-26-00895).
Same protocol as run_v2.job, plus:
  * HFNT: heart failure data without the follow-up time (admission-time variables only)
  * MIA : myocardial infarction data restricted to variables known at admission
          (UCI documentation: columns 93-95 and 100-105 are recorded on days 1-3 and are removed)
  * two further embedded selectors: elastic-net logistic regression and stability selection
  * C5 diagnostics (pre-C5 subset, inner / independent / test scores, C5 time) and the
    exact number of fitness calls used by every optimiser
  * test-row indices, so that subgroup results can be computed afterwards
"""
import os, sys, time, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier
import run_v2 as R
from data import DATASETS, Preprocessor
from data2 import CONF
from optim import METHODS
from optim2 import hyms_pso, relevance_scores
from optim3 import KNNEval2, ArchProblem, rescore_elite, smote_safe

warnings.filterwarnings("ignore")
OUT = os.environ.get("REV_OUT", "/home/claude/exp/results_rev")
os.makedirs(OUT, exist_ok=True)
MI_LATE = ["R_AB_1_n", "R_AB_2_n", "R_AB_3_n", "NA_R_1_n", "NA_R_2_n", "NA_R_3_n",
           "NOT_NA_1_n", "NOT_NA_2_n", "NOT_NA_3_n"]


def load_hfnt():
    X, y = DATASETS["HF"]()
    return X.drop(columns=["time"]), y


def load_mia():
    X, y = DATASETS["MI"]()
    return X.drop(columns=MI_LATE), y


ALL = dict(DATASETS); ALL.update(CONF); ALL["HFNT"] = load_hfnt; ALL["MIA"] = load_mia
R.ALL = ALL


def prepare(ds, run):
    X, y = ALL[ds]()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    pp = Preprocessor().fit(Xtr)
    A, B = pp.transform(Xtr), pp.transform(Xte)
    As, ys = smote_safe(A, ytr, run)
    return A, ytr, As, ys, B, yte, list(X.columns), np.asarray(Xte.index), np.asarray(Xtr.index)


def run_hyms(ev, ev_ind, D, X0, rel, seed, c5=True, **kw):
    prob = ArchProblem(ev, D, R.GAMMA)
    t0 = time.time()
    budget = R.BUDGET - (5 if c5 else 0)
    bx, bf, curve, iters = hyms_pso(prob, X0, R.T, np.random.default_rng(seed), rel=rel, budget=budget, **kw)
    t_search = time.time() - t0
    out = dict(nfe_search=int(prob.nfe), iters=int(iters))
    pre_mask = bx.astype(bool).copy()
    if c5:
        t1 = time.time()
        bx, bf, f2 = rescore_elite(prob, ev_ind, 5)
        out.update(c5_time=time.time() - t1, f_ind=float(f2))
    out.update(mask=bx.astype(bool), pre_mask=pre_mask, fit=float(bf), nsel=int(bx.sum()),
               curve=curve.astype(np.float32), time=time.time() - t0, t_search=t_search,
               score_inner=float(ev.acc(bx[None])[0]), score_ind=float(ev_ind.acc(bx[None])[0]),
               pre_score_inner=float(ev.acc(pre_mask[None])[0]), pre_score_ind=float(ev_ind.acc(pre_mask[None])[0]))
    return out


def stability_selection(As, ys, C, seed, B=50, frac=0.5, thr=0.6):
    multi = len(np.unique(ys)) > 2
    D = As.shape[1]
    cnt = np.zeros(D)
    sss = StratifiedShuffleSplit(n_splits=B, train_size=frac, random_state=seed)
    for tr, _ in sss.split(As, ys):
        m = LogisticRegression(C=C, l1_ratio=1.0, solver="saga" if multi else "liblinear", max_iter=500,
                               tol=1e-3, random_state=seed).fit(As[tr], ys[tr])
        cnt += (np.abs(m.coef_) > 1e-8).any(0)
    freq = cnt / B
    mask = freq >= thr
    if not mask.any():
        mask[np.argmax(freq)] = True
    return mask, freq


def job(args):
    ds, run = args
    path = f"{OUT}/{ds}_r{run}.pkl"
    if os.path.exists(path):
        return
    t0 = time.time()
    A, ytr, As, ys, B, yte, names, te_idx, tr_idx = prepare(ds, run)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run)
    ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    res = dict(ds=ds, run=run, names=names, yte=yte, D=D, te_idx=te_idx, tr_idx=tr_idx, rel=rel,
               fs={}, abl={}, base={}, filt={})
    for k, (mname, (_l, fn)) in enumerate(METHODS.items()):
        prob = ArchProblem(ev, D, R.GAMMA)
        ts = time.time()
        bx, bf, curve = fn(prob, X0, R.T, np.random.default_rng(run * 31 + k))
        r = dict(mask=bx.astype(bool), fit=float(bf), nsel=int(bx.sum()), curve=np.asarray(curve, np.float32),
                 time=time.time() - ts, score_inner=float(ev.acc(bx[None])[0]), nfe=int(prob.nfe))
        r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run)
        res["fs"][mname] = r
    kw = dict(R.HYMS_KW)
    r = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **kw)
    r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run, keep_scores=True)
    r["pre_eval"] = R.evaluate_mask(r["pre_mask"], As, ys, B, yte, run)
    r["train_eval"] = R.evaluate_mask(r["mask"], As, ys, A, ytr, run)
    # predictions of the four classifiers on the test rows (subgroup analysis)
    preds = {}
    for c in R.CLFS:
        clf = R.make_clf(c, run, len(np.unique(ytr)) > 2).fit(As[:, r["mask"]], ys)
        preds[c] = clf.predict(B[:, r["mask"]]).astype(np.int8)
    r["pred"] = preds
    res["fs"]["HYMS"] = r
    for name, akw in R.ABL.items():
        k2 = dict(kw); k2.update(akw)
        rr = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **k2)
        rr["eval"] = R.evaluate_mask(rr["mask"], As, ys, B, yte, run)
        res["abl"][name] = rr
    res["base"] = R.evaluate_mask(np.ones(D, bool), As, ys, B, yte, run,
                                  clfs=["LR", "NB", "KNN", "SVM", "DT", "RF", "XGB", "MLP"], keep_scores=True)
    res["base_train"] = R.evaluate_mask(np.ones(D, bool), As, ys, A, ytr, run)
    kk = res["fs"]["HYMS"]["nsel"]
    mi = mutual_info_classif(A, ytr, random_state=run)
    m_mi = np.zeros(D, bool); m_mi[np.argsort(-mi)[:kk]] = True
    multi = len(np.unique(ytr)) > 2
    lasso = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="l1", solver="saga" if multi else "liblinear",
                                 cv=5, scoring="balanced_accuracy", max_iter=500, tol=1e-3,
                                 random_state=run).fit(As, ys)
    m_l1 = (np.abs(lasso.coef_) > 1e-8).any(0)
    if not m_l1.any():
        m_l1[np.argmax(np.abs(lasso.coef_).max(0))] = True
    C_l1 = float(np.atleast_1d(lasso.C_)[0])
    enet = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="elasticnet", solver="saga",
                                l1_ratios=[0.2, 0.5, 0.8], cv=5, scoring="balanced_accuracy", max_iter=500,
                                tol=1e-3, random_state=run).fit(As, ys)
    m_en = (np.abs(enet.coef_) > 1e-8).any(0)
    if not m_en.any():
        m_en[np.argmax(np.abs(enet.coef_).max(0))] = True
    m_ss, freq_ss = stability_selection(As, ys, C_l1, run)
    rfe = RFE(RandomForestClassifier(n_estimators=100, random_state=run, n_jobs=1),
              n_features_to_select=kk, step=max(1, D // 20)).fit(As, ys)
    for nm, m in [("MI-Filter", m_mi), ("LASSO", m_l1), ("RFE-RF", rfe.support_), ("ENET", m_en), ("STABSEL", m_ss)]:
        res["filt"][nm] = dict(mask=m, nsel=int(m.sum()), eval=R.evaluate_mask(m, As, ys, B, yte, run))
    res["filt"]["LASSO"]["C"] = C_l1
    res["filt"]["ENET"]["C"] = float(np.atleast_1d(enet.C_)[0])
    res["filt"]["ENET"]["l1_ratio"] = float(np.atleast_1d(enet.l1_ratio_)[0])
    res["filt"]["STABSEL"]["freq"] = freq_ss
    res["time"] = time.time() - t0
    pickle.dump(res, open(path, "wb"))
    print(f"done {ds} r{run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    runs = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(1, 11))
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = [(d, r) for d in dss for r in runs]
    with Pool(nproc) as p:
        list(p.imap_unordered(job, jobs, chunksize=1))
