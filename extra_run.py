"""Extra analyses from the stored runs: training vs test balanced accuracy, pooled confusion matrices,
calibration (RF probabilities), model size, selection stability (Nogueira index), evaluations to reach
the final fitness, and ANOVA. Output: extra.pkl"""
import os, pickle, warnings, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve
from run_v2 import prepare, make_clf

warnings.filterwarnings("ignore")
RES = "/home/claude/exp/results_v2"
S = pickle.load(open("/home/claude/exp/stats3_all.pkl", "rb"))
DS, MT, BEST = S["DS"], S["MT"], S["bestclf"]
CLFS = ["SVM", "KNN", "DT", "RF"]


def n_params(clf, name, k):
    if name == "SVM":
        return int(clf.support_vectors_.size + clf.dual_coef_.size + np.size(clf.intercept_))
    if name == "KNN":
        return int(clf._fit_X.size)
    if name == "DT":
        return int(clf.tree_.node_count * 2)          # split feature/threshold or leaf value per node
    if name == "RF":
        return int(sum(e.tree_.node_count for e in clf.estimators_) * 2)


def one(a):
    ds, run = a
    R = pickle.load(open(f"{RES}/{ds}_r{run}.pkl", "rb"))
    A, ytr, As, ys, B, yte, names = prepare(ds, run)
    multi = len(np.unique(np.concatenate([ytr, yte]))) > 2
    out = dict(ds=ds, run=run, rows=[], cm=None, cal=None)
    for tag, mask in [("HYMS", R["fs"]["HYMS"]["mask"]), ("ALLF", np.ones(A.shape[1], bool))]:
        for c in CLFS:
            clf = make_clf(c, run, multi).fit(As[:, mask], ys)
            tr = balanced_accuracy_score(ytr, clf.predict(A[:, mask]))
            pr = clf.predict(B[:, mask])
            te = balanced_accuracy_score(yte, pr)
            size_kb = len(pickle.dumps(clf)) / 1024
            out["rows"].append(dict(ds=ds, run=run, set=tag, clf=c, train=tr, test=te, params=n_params(clf, c, mask.sum()),
                                    size_kb=size_kb, nsel=int(mask.sum())))
            if tag == "HYMS" and c == BEST[ds]:
                labels = np.unique(np.concatenate([ytr, yte]))
                out["cm"] = confusion_matrix(yte, pr, labels=labels)
            if c == "RF" and not multi:
                p = clf.predict_proba(B[:, mask])[:, 1]
                out.setdefault("calp", {})[tag] = (yte.astype(int), p.astype(np.float32))
    return out


def nogueira(M):
    """Stability of feature selection (Nogueira et al., 2018) for an (runs x D) binary matrix."""
    M = np.asarray(M, float); m, d = M.shape
    kbar = M.sum(1).mean()
    if kbar in (0, d):
        return 1.0
    s2 = M.var(0, ddof=1)
    return 1 - s2.mean() / ((kbar / d) * (1 - kbar / d))


if __name__ == "__main__":
    jobs = [(d, r) for d in DS for r in range(1, 11)]
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with Pool(nproc) as p:
        outs = list(p.imap_unordered(one, jobs, chunksize=1))
    rows = pd.DataFrame([r for o in outs for r in o["rows"]])
    cms = {}
    for o in outs:
        cms[o["ds"]] = cms.get(o["ds"], 0) + o["cm"]
    cal = {}
    for o in outs:
        for tag, (y, p) in o.get("calp", {}).items():
            cal.setdefault(o["ds"], {}).setdefault(tag, ([], []))
            cal[o["ds"]][tag][0].append(y); cal[o["ds"]][tag][1].append(p)
    calib = {}
    for d, v in cal.items():
        calib[d] = {}
        for tag, (ys_, ps_) in v.items():
            y, p = np.concatenate(ys_), np.concatenate(ps_)
            fy, fx = calibration_curve(y, p, n_bins=8, strategy="quantile")
            calib[d][tag] = dict(fx=fx, fy=fy, brier=brier_score_loss(y, p), y=y, p=p)
    # stability and evaluations-to-final
    stab, ev2b = [], []
    for d in DS:
        runs = [pickle.load(open(f"{RES}/{d}_r{r}.pkl", "rb")) for r in range(1, 11)]
        for m in MT:
            stab.append(dict(ds=d, method=m, stab=nogueira([R["fs"][m]["mask"] for R in runs])))
            for R in runs:
                c = np.asarray(R["fs"][m]["curve"], float)
                k = int(np.argmax(c >= c[-1] - 1e-9)) + 1
                ev2b.append(dict(ds=d, method=m, run=R["run"], evals=k * 40 + 40, frac=k / len(c)))
    pickle.dump(dict(rows=rows, cms=cms, calib=calib, stab=pd.DataFrame(stab), ev2b=pd.DataFrame(ev2b)),
                open("/home/claude/exp/extra.pkl", "wb"))
    print("extra done", rows.shape)
