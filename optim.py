"""Binary wrapper feature-selection optimisers: MT1-MT8 baselines.

All methods share: population P, iteration budget T, the same initial population, the same
fitness function  fit = gamma*Acc + (1-gamma)*(1-|S|/D)  and the same KNN (k=5) evaluator.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


class KNNEvaluator:
    """Vectorised k-NN (k=5, Euclidean) inner-CV accuracy for many feature masks at once.
    SMOTE is applied to each inner training fold only; validation folds are untouched."""

    def __init__(self, X, y, n_folds=5, k=5, seed=0, smote=True):
        self.k = k
        self.folds = []
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tr, va in skf.split(X, y):
            Xt, yt = X[tr], y[tr]
            if smote:
                Xt, yt = SMOTE(k_neighbors=5, random_state=seed).fit_resample(Xt, yt)
            order = np.argsort(-yt, kind="stable")          # positives first
            Xt, yt = Xt[order].astype(np.float32), yt[order]
            npos = int(yt.sum())
            Xv = X[va].astype(np.float32)
            self.folds.append((Xt, npos, Xv, y[va].astype(np.int8), (Xt ** 2), None))
        self.n_val = sum(len(f[3]) for f in self.folds)
        self.cache = {}
        self.n_calls = 0

    def _acc_one(self, m):
        idx = np.flatnonzero(m)
        correct = 0
        # Exact 5-NN majority vote for a binary task: the vote is positive iff the 3rd-nearest
        # positive is closer than the 3rd-nearest negative. The ||x_val||^2 term is a per-row
        # constant and does not change the ranking, so it is omitted.
        q = (self.k + 1) // 2 - 1
        for Xt, npos, Xv, yv, Xt2, _ in self.folds:
            d = Xt2[:, idx].sum(1)[None, :] - 2.0 * (Xv[:, idx] @ Xt[:, idx].T)
            dp = np.partition(d[:, :npos], q, axis=1)[:, q]
            dn = np.partition(d[:, npos:], q, axis=1)[:, q]
            pred = (dp < dn).astype(np.int8)
            correct += int((pred == yv).sum())
        return correct / self.n_val

    def acc(self, masks):
        out = np.zeros(len(masks))
        for i, m in enumerate(masks):
            if not m.any():
                out[i] = 0.0
                continue
            key = np.packbits(m).tobytes()
            v = self.cache.get(key)
            if v is None:
                v = self._acc_one(m)
                self.cache[key] = v
                self.n_calls += 1
            out[i] = v
        return out


class Problem:
    def __init__(self, evaluator, D, gamma=0.9):
        self.ev, self.D, self.gamma = evaluator, D, gamma
        self.nfe = 0

    def fit(self, masks):
        masks = masks.astype(bool)
        self.nfe += len(masks)
        a = self.ev.acc(masks)
        f = self.gamma * a + (1 - self.gamma) * (1 - masks.sum(1) / self.D)
        f[masks.sum(1) == 0] = 0.0
        return f


def _ensure_nonempty(X, rng):
    empty = ~X.any(1)
    for i in np.flatnonzero(empty):
        X[i, rng.integers(X.shape[1])] = True
    return X


# --------------------------------------------------------------------------------------
# MT1 BPSO, MT2 MBPSO (mutation), MT4 NPSO (ring lbest) share a core
# --------------------------------------------------------------------------------------
def _bpso_core(prob, X0, T, rng, vmax=4.0, c1=2.0, c2=2.0, mutation=False, ring=False):
    P, D = X0.shape
    X = X0.copy()
    V = rng.uniform(-vmax, vmax, (P, D))
    f = prob.fit(X)
    pb, pf = X.copy(), f.copy()
    curve = []
    for t in range(T):
        w = 0.9 - 0.5 * t / max(T - 1, 1)
        g = int(np.argmax(pf))
        if ring:
            L = np.zeros((P, D))
            for i in range(P):
                nb = [(i - 1) % P, i, (i + 1) % P]
                L[i] = pb[nb[int(np.argmax(pf[nb]))]]
        else:
            L = np.broadcast_to(pb[g].astype(float), (P, D))
        Xf = X.astype(float)
        V = w * V + c1 * rng.random((P, D)) * (pb - Xf) + c2 * rng.random((P, D)) * (L - Xf)
        V = np.clip(V, -vmax, vmax)
        X = rng.random((P, D)) < sigmoid(V)
        if mutation:
            X ^= rng.random((P, D)) < (1.0 / D)
        X = _ensure_nonempty(X, rng)
        f = prob.fit(X)
        imp = f > pf
        pb[imp], pf[imp] = X[imp], f[imp]
        curve.append(pf.max())
    g = int(np.argmax(pf))
    return pb[g], pf[g], np.array(curve)


def bpso(prob, X0, T, rng):
    return _bpso_core(prob, X0, T, rng)


def mbpso(prob, X0, T, rng):
    return _bpso_core(prob, X0, T, rng, mutation=True)


def npso(prob, X0, T, rng):
    return _bpso_core(prob, X0, T, rng, ring=True)


# --------------------------------------------------------------------------------------
# MT3 IDE-PSO: individual-difference adaptive parameters + DE perturbation of stagnant pbests
# --------------------------------------------------------------------------------------
def idepso(prob, X0, T, rng, vmax=4.0, stall=5, F=0.5, CR=0.9):
    P, D = X0.shape
    X = X0.copy()
    V = rng.uniform(-vmax, vmax, (P, D))
    f = prob.fit(X)
    pb, pf = X.copy(), f.copy()
    stag = np.zeros(P, int)
    curve = []
    for t in range(T):
        g = int(np.argmax(pf))
        span = max(f.max() - f.min(), 1e-12)
        idf = ((f.max() - f) / span)[:, None]           # 0 = best particle, 1 = worst
        w = 0.4 + 0.5 * idf                              # worse particles explore more
        c1 = 2.5 - idf
        c2 = 0.5 + 2.0 * (1 - idf)
        Xf = X.astype(float)
        V = w * V + c1 * rng.random((P, D)) * (pb - Xf) + c2 * rng.random((P, D)) * (pb[g] - Xf)
        V = np.clip(V, -vmax, vmax)
        X = rng.random((P, D)) < sigmoid(V)
        # DE/rand/1 (binary) on particles whose pbest has stalled
        for i in np.flatnonzero(stag >= stall):
            a, b, c = rng.choice([j for j in range(P) if j != i], 3, replace=False)
            mut = pb[a] ^ ((rng.random(D) < F) & (pb[b] ^ pb[c]))
            cross = rng.random(D) < CR
            cross[rng.integers(D)] = True
            X[i] = np.where(cross, mut, pb[i])
            stag[i] = 0
        X = _ensure_nonempty(X, rng)
        f = prob.fit(X)
        imp = f > pf
        pb[imp], pf[imp] = X[imp], f[imp]
        stag = np.where(imp, 0, stag + 1)
        curve.append(pf.max())
    g = int(np.argmax(pf))
    return pb[g], pf[g], np.array(curve)


# --------------------------------------------------------------------------------------
# MT5 MCPSO: master-slave multi-swarm cooperative PSO (1 master + 3 slaves)
# --------------------------------------------------------------------------------------
def mcpso(prob, X0, T, rng, M=4, vmax=4.0, c1=2.0, c2=2.0, c3=2.0):
    P, D = X0.shape
    m = P // M
    X = X0.copy()
    V = rng.uniform(-vmax, vmax, (P, D))
    f = prob.fit(X)
    pb, pf = X.copy(), f.copy()
    sw = np.repeat(np.arange(M), m)            # swarm 0 = master
    curve = []
    for t in range(T):
        w = 0.9 - 0.5 * t / max(T - 1, 1)
        G, gf = [], []
        for s in range(M):
            ids = np.flatnonzero(sw == s)
            j = ids[np.argmax(pf[ids])]
            G.append(pb[j]); gf.append(pf[j])
        G, gf = np.array(G, float), np.array(gf)
        sb = 1 + int(np.argmax(gf[1:]))
        phi = 1.0 if gf[0] > gf[sb] else (0.5 if gf[0] == gf[sb] else 0.0)
        Xf = X.astype(float)
        for s in range(M):
            ids = np.flatnonzero(sw == s)
            r1, r2, r3 = (rng.random((len(ids), D)) for _ in range(3))
            if s == 0:
                V[ids] = (w * V[ids] + c1 * r1 * (pb[ids] - Xf[ids])
                          + phi * c2 * r2 * (G[0] - Xf[ids])
                          + (1 - phi) * c3 * r3 * (G[sb] - Xf[ids]))
            else:
                V[ids] = w * V[ids] + c1 * r1 * (pb[ids] - Xf[ids]) + c2 * r2 * (G[s] - Xf[ids])
        V = np.clip(V, -vmax, vmax)
        X = rng.random((P, D)) < sigmoid(V)
        X = _ensure_nonempty(X, rng)
        f = prob.fit(X)
        imp = f > pf
        pb[imp], pf[imp] = X[imp], f[imp]
        curve.append(pf.max())
    g = int(np.argmax(pf))
    return pb[g], pf[g], np.array(curve)


# --------------------------------------------------------------------------------------
# MT6 GA
# --------------------------------------------------------------------------------------
def ga(prob, X0, T, rng, pc=0.9, elite=2, tour=3):
    P, D = X0.shape
    X = X0.copy()
    f = prob.fit(X)
    bx, bf = X[np.argmax(f)].copy(), f.max()
    curve = []
    pm = 1.0 / D
    for t in range(T):
        order = np.argsort(-f)
        new = [X[order[k]].copy() for k in range(elite)]
        while len(new) < P:
            par = []
            for _ in range(2):
                c = rng.choice(P, tour, replace=False)
                par.append(X[c[np.argmax(f[c])]])
            a, b = par[0].copy(), par[1].copy()
            if rng.random() < pc:
                msk = rng.random(D) < 0.5
                a[msk], b[msk] = par[1][msk], par[0][msk]
            a ^= rng.random(D) < pm
            b ^= rng.random(D) < pm
            new += [a, b]
        X = _ensure_nonempty(np.array(new[:P]), rng)
        f = prob.fit(X)
        if f.max() > bf:
            bf, bx = f.max(), X[np.argmax(f)].copy()
        curve.append(bf)
    return bx, bf, np.array(curve)


# --------------------------------------------------------------------------------------
# MT7 SCA (binary, S-shaped transfer)
# --------------------------------------------------------------------------------------
def sca(prob, X0, T, rng, a=2.0, zmax=6.0):
    P, D = X0.shape
    Z = np.where(X0, 1.0, -1.0) * rng.uniform(0, 2, (P, D))
    X = X0.copy()
    f = prob.fit(X)
    j = int(np.argmax(f))
    bx, bf, bz = X[j].copy(), f[j], Z[j].copy()
    curve = []
    for t in range(T):
        r1 = a - t * a / T
        r2 = rng.uniform(0, 2 * np.pi, (P, D))
        r3 = rng.uniform(0, 2, (P, D))
        r4 = rng.random((P, D))
        step = np.abs(r3 * bz - Z)
        Z = np.where(r4 < 0.5, Z + r1 * np.sin(r2) * step, Z + r1 * np.cos(r2) * step)
        Z = np.clip(Z, -zmax, zmax)
        X = _ensure_nonempty(rng.random((P, D)) < sigmoid(Z), rng)
        f = prob.fit(X)
        j = int(np.argmax(f))
        if f[j] > bf:
            bf, bx, bz = f[j], X[j].copy(), Z[j].copy()
        curve.append(bf)
    return bx, bf, np.array(curve)


# --------------------------------------------------------------------------------------
# MT8 ABC (bitwise binary ABC)
# --------------------------------------------------------------------------------------
def abc(prob, X0, T, rng, limit=20):
    P, D = X0.shape
    S = P // 2
    X = X0[:S].copy()
    f = prob.fit(X)
    trial = np.zeros(S, int)
    j = int(np.argmax(f)); bx, bf = X[j].copy(), f[j]
    curve = []

    def neighbour(i):
        k = rng.choice([q for q in range(S) if q != i])
        diff = X[i] ^ X[k]
        phi = rng.random(D) < 0.5
        v = X[i] ^ (phi & diff)
        if (v == X[i]).all():
            v[rng.integers(D)] ^= True
        return v

    for t in range(T):
        # employed bees
        cand = _ensure_nonempty(np.array([neighbour(i) for i in range(S)]), rng)
        fc = prob.fit(cand)
        better = fc > f
        X[better], f[better] = cand[better], fc[better]
        trial = np.where(better, 0, trial + 1)
        # onlooker bees (fitness-proportional)
        p = (f + 1e-12) / (f + 1e-12).sum()
        sel = rng.choice(S, S, p=p)
        cand = _ensure_nonempty(np.array([neighbour(i) for i in sel]), rng)
        fc = prob.fit(cand)
        for c, i in enumerate(sel):
            if fc[c] > f[i]:
                X[i], f[i], trial[i] = cand[c], fc[c], 0
            else:
                trial[i] += 1
        j = int(np.argmax(f))
        if f[j] > bf:
            bf, bx = f[j], X[j].copy()
        # scout bee
        s = int(np.argmax(trial))
        if trial[s] > limit:
            X[s] = _ensure_nonempty((rng.random((1, D)) < 0.5), rng)[0]
            f[s] = prob.fit(X[s:s + 1])[0]
            trial[s] = 0
        curve.append(bf)
    return bx, bf, np.array(curve)


METHODS = {
    "MT1": ("BPSO", bpso),
    "MT2": ("MBPSO", mbpso),
    "MT3": ("IDE-PSO", idepso),
    "MT4": ("NPSO", npso),
    "MT5": ("MCPSO", mcpso),
    "MT6": ("GA", ga),
    "MT7": ("SCA", sca),
    "MT8": ("ABC", abc),
}
