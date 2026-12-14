"""Development pilot: choose HyMS-PSO v2 settings without touching any test part.
Seed-0 split; its training part is divided into a search part (70%) and a development-validation part (30%)."""
import os, sys, time, pickle, warnings
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from sklearn.model_selection import train_test_split
from run_v2 import prepare, evaluate_mask, GAMMA
from optim2 import hyms_pso, relevance_scores
from optim3 import KNNEval2, ArchProblem, rescore_elite, smote_safe
from optim import KNNEvaluator, Problem
warnings.filterwarnings("ignore")
VAR = {
    "V0_acc_1x5": dict(metric="acc", rep=1, c5=False, kw={}),
    "V1_bacc_1x5": dict(metric="bacc", rep=1, c5=False, kw={}),
    "V2_bacc_2x5": dict(metric="bacc", rep=2, c5=False, kw={}),
    "V3_+C5": dict(metric="bacc", rep=2, c5=True, kw={}),
    "V4_+C5_dens": dict(metric="bacc", rep=2, c5=True, kw=dict(densities=(0.25, 0.4, 0.55, 0.7))),
}
ds = sys.argv[1]; seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
A, ytr, *_ = prepare(ds, 0)
S_, V_, ys_, yv_ = train_test_split(A, ytr, test_size=0.3, stratify=ytr, random_state=0)
Ss, yss = smote_safe(S_, ys_, 0)
D = A.shape[1]
rel = relevance_scores(S_, ys_, 0)
X0 = np.random.default_rng(1000).random((40, D)) >= 0.5
out = {}
for name, v in VAR.items():
    ev = KNNEval2(S_, ys_, repeats=v["rep"], seed=0, metric=v["metric"])
    ev_ind = KNNEval2(S_, ys_, repeats=2, seed=5000, metric=v["metric"])
    res = []
    for s in seeds:
        prob = ArchProblem(ev, D, GAMMA)
        bx, bf, _, _ = hyms_pso(prob, X0, 100, np.random.default_rng(s), rel=rel, budget=4040 - (5 if v["c5"] else 0), **v["kw"])
        if v["c5"]:
            bx, bf, _ = rescore_elite(prob, ev_ind, 5)
        e = evaluate_mask(bx.astype(bool), Ss, yss, V_, yv_, s)
        res.append((int(bx.sum()), np.mean([e[c]["BAcc"] for c in e]), np.mean([e[c]["Acc"] for c in e])))
    out[name] = res
    print(ds, name, "nsel %.1f  devBAcc %.4f  devAcc %.4f" % tuple(np.mean(res, 0)), flush=True)
pickle.dump(out, open(f"/home/claude/exp/results_v2/pilot_{ds}.pkl", "wb"))
