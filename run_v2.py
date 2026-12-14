"""Experiment driver for the final protocol (balanced-accuracy fitness, 2x5 inner CV).
Used for the development set (six cardiac datasets) and the confirmation set (eleven benchmarks)."""
import os, sys, time, pickle, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             matthews_corrcoef, cohen_kappa_score, balanced_accuracy_score, confusion_matrix)
from xgboost import XGBClassifier
from data import DATASETS, Preprocessor
from data2 import CONF
from optim import METHODS
from optim2 import hyms_pso, relevance_scores
from optim3 import KNNEval2, ArchProblem, rescore_elite, smote_safe

warnings.filterwarnings("ignore")
OUT = "/home/claude/exp/results_v2"
os.makedirs(OUT, exist_ok=True)
P, T, GAMMA, BUDGET = 40, 100, 0.9, 4040
CLFS = ["SVM", "KNN", "DT", "RF"]
HYMS_KW = dict(densities=(0.25, 0.4, 0.55, 0.7))   # locked after the development pilot (V4)
ALL = dict(DATASETS); ALL.update(CONF)


def make_clf(name, seed, multi):
    return {
        "SVM": lambda: SVC(kernel="rbf", C=1.0, gamma="scale", probability=multi, random_state=seed),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
        "DT": lambda: DecisionTreeClassifier(random_state=seed),
        "RF": lambda: RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        "LR": lambda: LogisticRegression(max_iter=3000),
        "NB": lambda: GaussianNB(),
        "XGB": lambda: XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8,
                                     colsample_bytree=0.8, n_jobs=1, random_state=seed, verbosity=0),
        "MLP": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1500, random_state=seed),
    }[name]()


def metrics(y, pred, S, classes):
    multi = len(classes) > 2
    cm = confusion_matrix(y, pred, labels=classes)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; tn = cm.sum() - tp - fp - fn
    spec = tn / np.maximum(tn + fp, 1)
    if multi:
        try:
            auc = roc_auc_score(y, S, multi_class="ovr", average="macro", labels=classes)
        except ValueError:
            auc = np.nan
        out = dict(Prec=precision_score(y, pred, average="macro", zero_division=0),
                   Rec=recall_score(y, pred, average="macro", zero_division=0),
                   Spec=float(spec.mean()), F1=f1_score(y, pred, average="macro", zero_division=0), AUC=auc)
    else:
        out = dict(Prec=precision_score(y, pred, zero_division=0), Rec=recall_score(y, pred, zero_division=0),
                   Spec=float(spec[0]), F1=f1_score(y, pred, zero_division=0), AUC=roc_auc_score(y, S))
    out.update(Acc=accuracy_score(y, pred), MCC=matthews_corrcoef(y, pred), Kappa=cohen_kappa_score(y, pred),
               BAcc=balanced_accuracy_score(y, pred))
    return out


def evaluate_mask(mask, Xtr, ytr, Xte, yte, seed, clfs=CLFS, keep_scores=False):
    classes = np.unique(np.concatenate([ytr, yte]))
    multi = len(classes) > 2
    out = {}
    for c in clfs:
        clf = make_clf(c, seed, multi).fit(Xtr[:, mask], ytr)
        pred = clf.predict(Xte[:, mask])
        if multi:
            S = clf.predict_proba(Xte[:, mask])
        else:
            S = clf.predict_proba(Xte[:, mask])[:, 1] if hasattr(clf, "predict_proba") and c != "SVM" \
                else clf.decision_function(Xte[:, mask])
        out[c] = metrics(yte, pred, S, classes)
        if keep_scores and not multi:
            out[c]["scores"] = np.asarray(S, np.float32)
    return out


def prepare(ds, run):
    X, y = ALL[ds]()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=run)
    pp = Preprocessor().fit(Xtr)
    A, B = pp.transform(Xtr), pp.transform(Xte)
    As, ys = smote_safe(A, ytr, run)
    return A, ytr, As, ys, B, yte, list(X.columns)


def run_hyms(ev, ev_ind, D, X0, rel, seed, c5=True, **kw):
    prob = ArchProblem(ev, D, GAMMA)
    t0 = time.time()
    budget = BUDGET - (5 if c5 else 0)
    bx, bf, curve, iters = hyms_pso(prob, X0, T, np.random.default_rng(seed), rel=rel, budget=budget, **kw)
    if c5:
        bx, bf, f2 = rescore_elite(prob, ev_ind, 5)
    return dict(mask=bx.astype(bool), fit=float(bf), nsel=int(bx.sum()), curve=curve.astype(np.float32),
                time=time.time() - t0, score_inner=float(ev.acc(bx[None])[0]))


ABL = {"H1_no_RGI": dict(rgi=False), "H2_no_VTF": dict(vshape=False), "H3_no_MLS": dict(mls=False),
       "H4_no_STR": dict(strs=False), "H5_no_C5": dict(c5=False)}


def job(args):
    ds, run = args
    path = f"{OUT}/{ds}_r{run}.pkl"
    if os.path.exists(path):
        return
    t0 = time.time()
    A, ytr, As, ys, B, yte, names = prepare(ds, run)
    D = A.shape[1]
    ev = KNNEval2(A, ytr, repeats=2, seed=run)
    ev_ind = KNNEval2(A, ytr, repeats=2, seed=run + 5000)
    X0 = np.random.default_rng(1000 + run).random((P, D)) >= 0.5
    rel = relevance_scores(A, ytr, run)
    res = dict(ds=ds, run=run, names=names, yte=yte, D=D, fs={}, abl={}, base={}, filt={})
    for k, (mname, (_l, fn)) in enumerate(METHODS.items()):
        prob = ArchProblem(ev, D, GAMMA)
        ts = time.time()
        bx, bf, curve = fn(prob, X0, T, np.random.default_rng(run * 31 + k))
        r = dict(mask=bx.astype(bool), fit=float(bf), nsel=int(bx.sum()), curve=np.asarray(curve, np.float32),
                 time=time.time() - ts, score_inner=float(ev.acc(bx[None])[0]))
        r["eval"] = evaluate_mask(r["mask"], As, ys, B, yte, run)
        res["fs"][mname] = r
    kw = dict(HYMS_KW)
    r = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **kw)
    r["eval"] = evaluate_mask(r["mask"], As, ys, B, yte, run, keep_scores=True)
    res["fs"]["HYMS"] = r
    for name, akw in ABL.items():
        k2 = dict(kw); k2.update(akw)
        rr = run_hyms(ev, ev_ind, D, X0, rel, run * 31 + 9, **k2)
        rr["eval"] = evaluate_mask(rr["mask"], As, ys, B, yte, run)
        res["abl"][name] = rr
    res["base"] = evaluate_mask(np.ones(D, bool), As, ys, B, yte, run,
                                clfs=["LR", "NB", "KNN", "SVM", "DT", "RF", "XGB", "MLP"], keep_scores=True)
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
    rfe = RFE(RandomForestClassifier(n_estimators=100, random_state=run, n_jobs=1),
              n_features_to_select=kk, step=max(1, D // 20)).fit(As, ys)
    for nm, m in [("MI-Filter", m_mi), ("LASSO", m_l1), ("RFE-RF", rfe.support_)]:
        res["filt"][nm] = dict(mask=m, nsel=int(m.sum()), eval=evaluate_mask(m, As, ys, B, yte, run))
    pickle.dump(res, open(path, "wb"))
    print(f"done {ds} r{run} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    runs = [int(r) for r in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(1, 11))
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    jobs = [(d, r) for d in dss for r in runs]
    with Pool(nproc) as p:
        list(p.imap_unordered(job, jobs, chunksize=1))
