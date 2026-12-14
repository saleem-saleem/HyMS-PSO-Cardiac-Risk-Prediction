"""HyMS-PSO v2 support: balanced-accuracy fitness with repeated inner CV (binary and multi-class),
problem wrapper with an evaluation archive, and elite re-scoring (C5)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE


def smote_safe(X, y, seed):
    cnt = np.bincount(y)
    cnt = cnt[cnt > 0]
    if len(cnt) < 2 or cnt.min() < 2 or cnt.min() == cnt.max():
        return X, y
    k = int(min(5, cnt.min() - 1))
    return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)


class KNNEval2:
    """k-NN (k=5) inner CV score of a feature mask. metric='bacc' (balanced accuracy, default) or 'acc'.
    repeats x n_folds stratified CV; SMOTE on training folds only; validation folds untouched."""

    def __init__(self, X, y, n_folds=5, repeats=2, k=5, seed=0, smote=True, metric="bacc"):
        self.k, self.metric = k, metric
        self.classes = np.unique(y)
        self.C = len(self.classes)
        self.reps = []
        for r in range(repeats):
            folds = []
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed + 101 * r)
            for tr, va in skf.split(X, y):
                Xt, yt = (smote_safe(X[tr], y[tr], seed + r) if smote else (X[tr], y[tr]))
                order = np.argsort(-yt, kind="stable") if self.C == 2 else np.arange(len(yt))
                Xt, yt = Xt[order].astype(np.float32), yt[order]
                folds.append((Xt, yt, int((yt == 1).sum()), X[va].astype(np.float32), y[va], Xt ** 2))
            self.reps.append(folds)
        self.yall = [np.concatenate([f[4] for f in folds]) for folds in self.reps]
        self.cache = {}
        self.n_calls = 0

    def _pred(self, idx, Xt, yt, npos, Xv, Xt2):
        d = Xt2[:, idx].sum(1)[None, :] - 2.0 * (Xv[:, idx] @ Xt[:, idx].T)
        if self.C == 2 and npos >= 3 and len(yt) - npos >= 3:
            q = (self.k + 1) // 2 - 1
            dp = np.partition(d[:, :npos], q, axis=1)[:, q]
            dn = np.partition(d[:, npos:], q, axis=1)[:, q]
            return (dp < dn).astype(int)
        nn = np.argpartition(d, self.k, axis=1)[:, :self.k]
        lab = yt[nn]
        votes = (lab[:, :, None] == self.classes[None, None, :]).sum(1)
        return self.classes[np.argmax(votes, 1)]

    def _score_one(self, m):
        idx = np.flatnonzero(m)
        out = []
        for folds, yall in zip(self.reps, self.yall):
            pred = np.concatenate([self._pred(idx, Xt, yt, npos, Xv, Xt2) for Xt, yt, npos, Xv, yv, Xt2 in folds])
            if self.metric == "acc":
                out.append((pred == yall).mean())
            else:
                out.append(np.mean([(pred[yall == c] == c).mean() for c in self.classes]))
        return float(np.mean(out))

    def acc(self, masks):
        res = np.zeros(len(masks))
        for i, m in enumerate(masks):
            if not m.any():
                continue
            key = np.packbits(m).tobytes()
            v = self.cache.get(key)
            if v is None:
                v = self._score_one(m)
                self.cache[key] = v
                self.n_calls += 1
            res[i] = v
        return res


class ArchProblem:
    """Fitness F = gamma*score + (1-gamma)*(1-|S|/D); counts every call; keeps the best masks seen."""

    def __init__(self, ev, D, gamma=0.9):
        self.ev, self.D, self.gamma = ev, D, gamma
        self.nfe = 0
        self.arch = {}

    def fit(self, masks):
        masks = masks.astype(bool)
        self.nfe += len(masks)
        a = self.ev.acc(masks)
        f = self.gamma * a + (1 - self.gamma) * (1 - masks.sum(1) / self.D)
        f[masks.sum(1) == 0] = 0.0
        for m, v in zip(masks, f):
            k = np.packbits(m).tobytes()
            if k not in self.arch:
                self.arch[k] = (v, m.copy())
        return f

    def elite(self, n=5):
        items = sorted(self.arch.values(), key=lambda t: -t[0])[:n]
        return [m for _, m in items], [v for v, _ in items]


def rescore_elite(prob, ev_ind, n=5):
    """C5: re-score the n best distinct subsets on an independent CV partition; return the best."""
    masks, fits = prob.elite(n)
    g = prob.gamma
    s = ev_ind.acc(np.array(masks))
    f2 = g * s + (1 - g) * (1 - np.array([m.sum() for m in masks]) / prob.D)
    j = int(np.argmax(f2))
    return masks[j], fits[j], float(f2[j])
