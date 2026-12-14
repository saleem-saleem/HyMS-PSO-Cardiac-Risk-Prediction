"""Scalability stress test on synthetic data with a known set of 10 informative features.
D grows from 50 to 5,000 at n = 200. Records search time, peak memory, fitness, subset size,
recovery of informative features and test balanced accuracy. Usage: python3 scal_run.py [nproc]"""
import os, sys, time, pickle, warnings, tracemalloc
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from optim import METHODS
from optim2 import relevance_scores
from optim3 import KNNEval2, ArchProblem, smote_safe
from run_v2 import evaluate_mask, run_hyms, HYMS_KW, GAMMA, P, T

warnings.filterwarnings("ignore")
OUT = "/home/claude/exp/results_scal"
os.makedirs(OUT, exist_ok=True)
DIMS = [50, 100, 250, 500, 1000, 2000, 5000]
RUNS = [1, 2, 3]
BASE = ["MT1", "MT6", "MT8"]
INF = 10


def data(D, run):
    X, y = make_classification(n_samples=200, n_features=D, n_informative=INF, n_redundant=0, n_repeated=0,
                               n_clusters_per_class=2, class_sep=1.0, flip_y=0.02, weights=[0.65, 0.35],
                               shuffle=False, random_state=run)
    perm = np.random.default_rng(run).permutation(D)          # hide the informative columns
    X = X[:, perm]
    inf_mask = np.isin(perm, np.arange(INF))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    sc = MinMaxScaler().fit(Xtr)
    A, B = sc.transform(Xtr), np.clip(sc.transform(Xte), -0.5, 1.5)
    As, ys = smote_safe(A, ytr, run)
    return A, ytr, As, ys, B, yte, inf_mask


def job(a):
    D, run = a
    path = f"{OUT}/D{D}_r{run}.pkl"
    if os.path.exists(path):
        return
    A, ytr, As, ys, B, yte, inf = data(D, run)
    ev = KNNEval2(A, ytr, repeats=2, seed=run)
    ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((P, D)) >= 0.5
    res = dict(D=D, run=run, fs={})
    keys = list(METHODS)
    for m in BASE + ["HYMS"]:
        tracemalloc.start(); t0 = time.time()
        if m == "HYMS":
            rel = relevance_scores(A, ytr, run)
            r = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **HYMS_KW)
            mask, fit = r["mask"], r["fit"]
        else:
            prob = ArchProblem(ev, D, GAMMA)
            bx, fit, _ = METHODS[m][1](prob, X0, T, np.random.default_rng(run * 31 + keys.index(m)))
            mask = bx.astype(bool)
        tt = time.time() - t0; _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        e = evaluate_mask(mask, As, ys, B, yte, run)
        res["fs"][m] = dict(time=tt, peak_mb=peak / 2 ** 20, fit=float(fit), nsel=int(mask.sum()),
                            recall=float((mask & inf).sum() / INF), prec=float((mask & inf).sum() / max(1, mask.sum())),
                            bacc=float(np.mean([e[c]["BAcc"] for c in e])))
    pickle.dump(res, open(path, "wb"))
    print("done D", D, "r", run, {m: round(v["time"]) for m, v in res["fs"].items()}, flush=True)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = sorted([(D, r) for D in DIMS for r in RUNS], key=lambda j: -j[0])
    with Pool(nproc) as p:
        list(p.imap_unordered(job, jobs, chunksize=1))
