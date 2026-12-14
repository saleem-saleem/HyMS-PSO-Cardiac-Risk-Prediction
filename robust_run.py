"""Robustness experiment: HyMS-PSO and the three strongest baseline wrappers under injected
missingness, reduced minority class and label noise. Clean level (0) reuses the main protocol.
Usage: python3 robust_run.py [nproc]"""
import os, sys, time, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
from data import Preprocessor
from optim import METHODS
from optim2 import relevance_scores
from optim3 import KNNEval2, ArchProblem, smote_safe
from run_v2 import ALL, evaluate_mask, run_hyms, HYMS_KW, GAMMA, P, T

warnings.filterwarnings("ignore")
OUT = "/home/claude/exp/results_rob"
os.makedirs(OUT, exist_ok=True)
DSS = ["UHD", "HF", "SPT", "SPTF", "STL"]
COND = {"miss": [0.1, 0.2, 0.3], "imb": [0.75, 0.5, 0.25], "noise": [0.05, 0.1, 0.2]}
RUNS = [1, 2, 3, 4, 5]
BASE = ["MT1", "MT6", "MT8"]          # BPSO, GA, ABC: strongest baselines on pooled rank


def prepare_pert(ds, run, cond, lvl):
    X, y = ALL[ds]()
    rng = np.random.default_rng(10_000 + run)
    X = X.astype(float).copy()
    if cond == "miss":
        m = rng.random(X.shape) < lvl
        X = X.mask(m)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    ytr = np.asarray(ytr).copy()
    if cond == "imb":
        pos = np.flatnonzero(ytr == 1); keep = rng.choice(pos, max(3, int(round(lvl * len(pos)))), replace=False)
        idx = np.sort(np.concatenate([np.flatnonzero(ytr == 0), keep]))
        Xtr, ytr = Xtr.iloc[idx], ytr[idx]
    if cond == "noise":
        f = rng.choice(len(ytr), int(round(lvl * len(ytr))), replace=False)
        ytr[f] = 1 - ytr[f]
    pp = Preprocessor().fit(Xtr)
    A, B = pp.transform(Xtr), pp.transform(Xte)
    As, ys = smote_safe(A, ytr, run)
    return A, ytr, As, ys, B, np.asarray(yte)


def job(a):
    ds, cond, lvl, run = a
    path = f"{OUT}/{ds}_{cond}_{lvl}_r{run}.pkl"
    if os.path.exists(path):
        return
    t0 = time.time()
    A, ytr, As, ys, B, yte = prepare_pert(ds, run, cond, lvl)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run)
    ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    res = dict(ds=ds, cond=cond, lvl=lvl, run=run, fs={})
    keys = list(METHODS)
    for m in BASE:
        k = keys.index(m)
        prob = ArchProblem(ev, D, GAMMA)
        bx, bf, _ = METHODS[m][1](prob, X0, T, np.random.default_rng(run * 31 + k))
        res["fs"][m] = dict(mask=bx.astype(bool), nsel=int(bx.sum()), eval=evaluate_mask(bx.astype(bool), As, ys, B, yte, run))
    r = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **HYMS_KW)
    res["fs"]["HYMS"] = dict(mask=r["mask"], nsel=r["nsel"], eval=evaluate_mask(r["mask"], As, ys, B, yte, run))
    res["fs"]["ALLF"] = dict(mask=np.ones(D, bool), nsel=D, eval=evaluate_mask(np.ones(D, bool), As, ys, B, yte, run))
    pickle.dump(res, open(path, "wb"))
    print(f"done {ds} {cond} {lvl} r{run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = [(d, c, l, r) for d in DSS for c in COND for l in COND[c] for r in RUNS]
    jobs.sort(key=lambda j: (j[3], j[0]))
    with Pool(nproc) as p:
        list(p.imap_unordered(job, jobs, chunksize=1))
