"""Additional revision experiments (IBMED-D-26-00895).
Usage: python3 rev_extra.py <task> [nproc]
  strict  : HyMS-PSO with a hard cap of exactly 4,040 fitness calls (last iteration truncated)
  gamma   : sensitivity to the fitness weight gamma (0.70, 0.80, 0.90, 0.95, 0.99)
  loso    : UCI heart disease, leave-one-site-out evaluation
  impute  : alternative imputation (median/mode; missingness indicators)
  nested  : imputation and scaling refitted inside every inner training fold
  filt    : elastic net, stability selection and LASSO on LEUK and PROS
  scal    : scalability at D = 12,600 with component timing and peak memory
"""
import os, sys, time, pickle, warnings, tracemalloc
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from multiprocessing import Pool
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegressionCV
import run_v2 as R
import rev_run as V
from data import DATASETS, Preprocessor, feature_types, HD_COLS, ROOT
from optim import METHODS
from optim2 import hyms_pso, relevance_scores
from optim3 import KNNEval2, ArchProblem, rescore_elite, smote_safe

warnings.filterwarnings("ignore")
OUT = "/home/claude/exp/results_extra"
os.makedirs(OUT, exist_ok=True)
ALL = V.ALL


class StrictProblem(ArchProblem):
    """Never exceeds the cap: in the last call only the first (cap - nfe) subsets are scored."""
    def __init__(self, ev, D, gamma, cap):
        super().__init__(ev, D, gamma); self.cap = cap

    def fit(self, masks):
        r = self.cap - self.nfe
        if r >= len(masks):
            return super().fit(masks)
        out = np.full(len(masks), -1.0)
        if r > 0:
            out[:r] = super().fit(masks[:r])
        return out


def hyms(ev, ev_ind, D, X0, rel, seed, gamma=0.9, strict=False, c5=True):
    budget = R.BUDGET - (5 if c5 else 0)
    prob = StrictProblem(ev, D, gamma, budget) if strict else ArchProblem(ev, D, gamma)
    t0 = time.time()
    bx, bf, curve, it = hyms_pso(prob, X0, R.T, np.random.default_rng(seed), rel=rel, budget=budget, **R.HYMS_KW)
    nfe = prob.nfe
    if c5:
        bx, bf, _ = rescore_elite(prob, ev_ind, 5)
    return dict(mask=bx.astype(bool), fit=float(bf), nsel=int(bx.sum()), nfe=int(nfe), time=time.time() - t0)


def ev_mean(e):
    return float(np.mean([e[c]["BAcc"] for c in e]))


# ------------------------------------------------------------------ strict budget / gamma
def job_strict(a):
    ds, run = a
    path = f"{OUT}/strict_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    A, ytr, As, ys, B, yte, names, _, _ = V.prepare(ds, run)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run); ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    r = hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, strict=True)
    r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run)
    pickle.dump(r, open(path, "wb")); print("strict", ds, run, r["nfe"], flush=True)


GAMMAS = [0.7, 0.8, 0.95, 0.99]


def job_gamma(a):
    ds, run = a
    path = f"{OUT}/gamma_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    A, ytr, As, ys, B, yte, names, _, _ = V.prepare(ds, run)
    D = A.shape[1]
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    out = {}
    for g in GAMMAS:
        ev = KNNEval2(A, ytr, repeats=2, seed=run); ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
        r = hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, gamma=g)
        r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run)
        r["inner"] = float(ev.acc(r["mask"][None])[0])
        out[g] = r
    pickle.dump(out, open(path, "wb")); print("gamma", ds, run, flush=True)


# ------------------------------------------------------------------ leave-one-site-out (UHD)
SITES = ["cleveland", "hungarian", "switzerland", "va"]


def load_uhd_sites():
    parts = []
    for s in SITES:
        d = pd.read_csv(f"{ROOT}/bb6b1f48-heartdisease/processed.{s}.data", header=None, na_values="?")
        d["site"] = s; parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.columns = HD_COLS + ["num", "site"]
    X = d[HD_COLS].astype(float)
    X.loc[X["chol"] == 0, "chol"] = np.nan
    X.loc[X["trestbps"] == 0, "trestbps"] = np.nan
    return X, (d["num"] > 0).astype(int).values, d["site"].values


def job_loso(a):
    site, seed = a
    path = f"{OUT}/loso_{site}_s{seed}.pkl"
    if os.path.exists(path): return
    X, y, s = load_uhd_sites()
    tr, te = s != site, s == site
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    pp = Preprocessor().fit(Xtr)
    A, B = pp.transform(Xtr), pp.transform(Xte)
    As, ys = smote_safe(A, ytr, seed)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=seed); ev_ind = KNNEval2(A, ytr, repeats=2, seed=seed + 5000)
    X0 = np.random.default_rng(1000 + seed).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, seed)
    res = dict(site=site, seed=seed, n_te=int(te.sum()), pos_te=int(yte.sum()), fs={})
    keys = list(METHODS)
    for m in ["MT1", "MT6", "MT8"]:
        prob = ArchProblem(ev, D, R.GAMMA)
        bx, bf, _ = METHODS[m][1](prob, X0, R.T, np.random.default_rng(seed * 31 + keys.index(m)))
        res["fs"][m] = dict(mask=bx.astype(bool), eval=R.evaluate_mask(bx.astype(bool), As, ys, B, yte, seed))
    r = hyms(ev, ev_ind, D, X0, rel, seed * 31 + 9)
    res["fs"]["HYMS"] = dict(mask=r["mask"], eval=R.evaluate_mask(r["mask"], As, ys, B, yte, seed))
    res["fs"]["ALLF"] = dict(mask=np.ones(D, bool), eval=R.evaluate_mask(np.ones(D, bool), As, ys, B, yte, seed))
    lasso = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="l1", solver="liblinear", cv=5,
                                 scoring="balanced_accuracy", max_iter=500, random_state=seed).fit(As, ys)
    m = (np.abs(lasso.coef_) > 1e-8).any(0)
    res["fs"]["LASSO"] = dict(mask=m, eval=R.evaluate_mask(m, As, ys, B, yte, seed))
    pickle.dump(res, open(path, "wb")); print("loso", site, seed, flush=True)


# ------------------------------------------------------------------ imputation alternatives / nested preprocessing
class PreprocAlt(Preprocessor):
    """mode='median': binary -> training mode, nominal -> mode, numeric -> median.
       mode='indicator': as in the main protocol plus a 0/1 missingness indicator for every
       variable with missing training values."""
    def __init__(self, mode):
        self.mode = mode

    def fit(self, X):
        self.types = feature_types(X)
        self.fill = {}
        for c, t in self.types.items():
            col = X[c].dropna()
            if self.mode == "median":
                self.fill[c] = (col.mode().iloc[0] if t in ("binary", "nominal") else col.median()) if len(col) else 0.0
            else:
                self.fill[c] = 0.0 if t == "binary" else (col.mode().iloc[0] if t == "nominal" else col.mean()) if len(col) else 0.0
        self.ind = [c for c in X.columns if X[c].isna().any()] if self.mode == "indicator" else []
        Xf = self._aug(X)
        self.mn = Xf.min().values; rng = Xf.max().values - self.mn; rng[rng == 0] = 1.0; self.rng = rng
        return self

    def _aug(self, X):
        Xf = X.fillna(self.fill)
        for c in self.ind:
            Xf[c + "_missing"] = X[c].isna().astype(float).values
        return Xf

    def transform(self, X):
        return np.clip((self._aug(X).values.astype(float) - self.mn) / self.rng, -0.5, 1.5)


class KNNEvalNested(KNNEval2):
    """Inner CV where imputation and min-max scaling are refitted on every inner training fold."""
    def __init__(self, Xraw, y, n_folds=5, repeats=2, k=5, seed=0):
        self.k, self.metric = k, "bacc"
        self.classes = np.unique(y); self.C = len(self.classes)
        self.reps = []
        for r in range(repeats):
            folds = []
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 101 * r)
            for tr, va in skf.split(Xraw, y):
                pp = Preprocessor().fit(Xraw.iloc[tr])
                Xt, Xv = pp.transform(Xraw.iloc[tr]), pp.transform(Xraw.iloc[va])
                Xt, yt = smote_safe(Xt, y[tr], seed + r)
                order = np.argsort(-yt, kind="stable") if self.C == 2 else np.arange(len(yt))
                Xt, yt = Xt[order].astype(np.float32), yt[order]
                folds.append((Xt, yt, int((yt == 1).sum()), Xv.astype(np.float32), y[va], Xt ** 2))
            self.reps.append(folds)
        self.yall = [np.concatenate([f[4] for f in folds]) for folds in self.reps]
        self.cache = {}; self.n_calls = 0


def job_prep(a):
    ds, run, mode = a
    path = f"{OUT}/prep_{mode}_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    X, y = ALL[ds]()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    if mode == "nested":
        pp = Preprocessor().fit(Xtr)
        A, B = pp.transform(Xtr), pp.transform(Xte)
        ev = KNNEvalNested(Xtr.reset_index(drop=True), ytr, repeats=2, seed=run)
        ev_ind = KNNEvalNested(Xtr.reset_index(drop=True), ytr, repeats=2, seed=run + 5000)
        names = list(X.columns)
    else:
        pp = PreprocAlt(mode).fit(Xtr)
        A, B = pp.transform(Xtr), pp.transform(Xte)
        ev = KNNEval2(A, ytr, repeats=2, seed=run); ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
        names = list(pp._aug(Xtr.iloc[:2]).columns)
    As, ys = smote_safe(A, ytr, run)
    D = A.shape[1]
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    r = hyms(ev, ev_ind, D, X0, rel, run * 31 + 9)
    r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run)
    r["allf"] = R.evaluate_mask(np.ones(D, bool), As, ys, B, yte, run)
    r["names"] = names
    pickle.dump(r, open(path, "wb")); print("prep", mode, ds, run, flush=True)


# ------------------------------------------------------------------ admission-time MI (reduced set of methods)
def job_mia(a):
    ds, run = a
    path = f"{OUT}/mia_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    A, ytr, As, ys, B, yte, names, _, _ = V.prepare(ds, run)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run); ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    res = dict(ds=ds, run=run, names=names, fs={})
    keys = list(METHODS)
    for m in ["MT6", "MT8"]:
        prob = ArchProblem(ev, D, R.GAMMA)
        bx, bf, _ = METHODS[m][1](prob, X0, R.T, np.random.default_rng(run * 31 + keys.index(m)))
        res["fs"][m] = dict(mask=bx.astype(bool), fit=float(bf), eval=R.evaluate_mask(bx.astype(bool), As, ys, B, yte, run))
    r = hyms(ev, ev_ind, D, X0, rel, run * 31 + 9)
    res["fs"]["HYMS"] = dict(mask=r["mask"], fit=r["fit"], eval=R.evaluate_mask(r["mask"], As, ys, B, yte, run))
    res["fs"]["ALLF"] = dict(mask=np.ones(D, bool), eval=R.evaluate_mask(np.ones(D, bool), As, ys, B, yte, run))
    lasso = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="l1", solver="liblinear", cv=5,
                                 scoring="balanced_accuracy", max_iter=500, tol=1e-3, random_state=run).fit(As, ys)
    m = (np.abs(lasso.coef_) > 1e-8).any(0)
    res["fs"]["LASSO"] = dict(mask=m, eval=R.evaluate_mask(m, As, ys, B, yte, run))
    pickle.dump(res, open(path, "wb")); print("mia", ds, run, flush=True)


# ------------------------------------------------------------------ MI: HyMS-PSO only, with test scores (ROC figure, stability)
def job_mih(a):
    ds, run = a
    path = f"{OUT}/mih_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    A, ytr, As, ys, B, yte, names, _, _ = V.prepare(ds, run)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run); ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    r = V.run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **R.HYMS_KW)
    r["eval"] = R.evaluate_mask(r["mask"], As, ys, B, yte, run, keep_scores=True)
    r["yte"] = yte
    pickle.dump(r, open(path, "wb")); print("mih", ds, run, flush=True)


# ------------------------------------------------------------------ embedded selectors on LEUK / PROS
def job_filt(a):
    ds, run = a
    path = f"{OUT}/filt_{ds}_r{run}.pkl"
    if os.path.exists(path): return
    A, ytr, As, ys, B, yte, names, _, _ = V.prepare(ds, run)
    lasso = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="l1", solver="liblinear", cv=5,
                                 scoring="balanced_accuracy", max_iter=500, tol=1e-3, random_state=run).fit(As, ys)
    m_l1 = (np.abs(lasso.coef_) > 1e-8).any(0)
    C_l1 = float(np.atleast_1d(lasso.C_)[0])
    enet = LogisticRegressionCV(Cs=np.logspace(-3, 1, 8), penalty="elasticnet", solver="saga", l1_ratios=[0.2, 0.5, 0.8],
                                cv=5, scoring="balanced_accuracy", max_iter=500, tol=1e-3, random_state=run).fit(As, ys)
    m_en = (np.abs(enet.coef_) > 1e-8).any(0)
    m_ss, freq = V.stability_selection(As, ys, C_l1, run)
    res = {}
    for nm, m in [("LASSO", m_l1), ("ENET", m_en), ("STABSEL", m_ss)]:
        res[nm] = dict(mask=m, nsel=int(m.sum()), eval=R.evaluate_mask(m, As, ys, B, yte, run))
    res["LASSO"]["C"] = C_l1
    res["ENET"]["C"] = float(np.atleast_1d(enet.C_)[0]); res["ENET"]["l1_ratio"] = float(np.atleast_1d(enet.l1_ratio_)[0])
    pickle.dump(res, open(path, "wb")); print("filt", ds, run, {k: v["nsel"] for k, v in res.items()}, flush=True)


# ------------------------------------------------------------------ scalability at 12,600 features
def job_scal(a):
    D, run, m = a
    path = f"{OUT}/scal_D{D}_r{run}_{m}.pkl"
    if os.path.exists(path): return
    import scal_run as S
    A, ytr, As, ys, B, yte, inf = S.data(D, run)
    tracemalloc.start(); t0 = time.time()
    ev = KNNEval2(A, ytr, repeats=2, seed=run)
    t_ev = time.time() - t0
    X0 = np.random.default_rng(1000 + run).random((R.P, D)) >= 0.5
    out = dict(D=D, run=run, m=m, t_eval_setup=t_ev)
    if m == "HYMS":
        t1 = time.time(); rel = relevance_scores(A, ytr, run); out["t_mi"] = time.time() - t1
        ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
        prob = ArchProblem(ev, D, R.GAMMA)
        t2 = time.time()
        bx, bf, curve, it = hyms_pso(prob, X0, R.T, np.random.default_rng(run * 31 + 9), rel=rel,
                                     budget=R.BUDGET - 5, **R.HYMS_KW)
        out["t_search"] = time.time() - t2
        t3 = time.time(); bx, bf, _ = rescore_elite(prob, ev_ind, 5); out["t_c5"] = time.time() - t3
        out["n_eval_unique"] = ev.n_calls
    else:
        prob = ArchProblem(ev, D, R.GAMMA)
        t2 = time.time()
        bx, bf, _ = METHODS[m][1](prob, X0, R.T, np.random.default_rng(run * 31 + list(METHODS).index(m)))
        out["t_search"] = time.time() - t2
        out["n_eval_unique"] = ev.n_calls
    out["time"] = time.time() - t0
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    mask = bx.astype(bool)
    e = R.evaluate_mask(mask, As, ys, B, yte, run)
    out.update(peak_mb=peak / 2 ** 20, fit=float(bf), nsel=int(mask.sum()), recall=float((mask & inf).sum() / 10),
               prec=float((mask & inf).sum() / max(1, mask.sum())), bacc=ev_mean(e))
    pickle.dump(out, open(path, "wb")); print("scal", D, run, m, round(out["time"]), flush=True)


if __name__ == "__main__":
    task = sys.argv[1]
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    RUNS = list(range(1, 11))
    if task == "strict":
        dss = ["HFNT", "UHD", "STL", "SPT", "SPTF", "SAH", "HEP", "WINE", "SON", "ION", "WDBC", "DERM", "VEH"]
        jobs, fn = [(d, r) for d in dss for r in RUNS], job_strict
    elif task == "gamma":
        dss = ["HFNT", "UHD", "STL", "SPT", "SPTF", "SAH"]
        jobs, fn = [(d, r) for d in dss for r in RUNS], job_gamma
    elif task == "loso":
        jobs, fn = [(s, k) for s in SITES for k in [1, 2, 3, 4, 5]], job_loso
    elif task == "prep":
        jobs = [(d, r, m) for m in ["median", "indicator", "nested"] for d, rr in [("UHD", RUNS), ("MIA", RUNS[:5])] for r in rr]
        fn = job_prep
    elif task == "mih":
        jobs, fn = [("MI", r) for r in RUNS], job_mih
    elif task == "mia":
        jobs, fn = [("MIA", r) for r in RUNS], job_mia
    elif task == "filt":
        dl = sys.argv[3].split(",") if len(sys.argv) > 3 else ["LEUK", "PROS"]
        jobs, fn = [(d, r) for d in dl for r in RUNS], job_filt
    elif task == "scal":
        jobs, fn = [(12600, r, "HYMS") for r in [1, 2, 3]] + [(12600, 1, m) for m in ["MT6", "MT8", "MT1"]], job_scal
    with Pool(nproc) as p:
        list(p.imap_unordered(fn, jobs, chunksize=1))
