"""HyMS-PSO: Hybrid Memetic Multi-Swarm Binary PSO for wrapper feature selection.

Components (each targets a limitation of conventional binary multi-swarm PSO):
  C1 Relevance-guided, density-stratified initialisation (RGI)
  C2 V-shaped transfer with bit-flip position rule (VTF)
  C3 Relevance-guided memetic local search on sub-swarm leaders (MLS)
  C4 Stagnation-triggered partial restart around the global best (STR)
  plus multi-swarm migration (Phi) and ring-neighbourhood learning,
  a personal-best term, and fitness-rank adaptive inertia.
The evaluation budget (number of fitness calls, cache hits included) is identical to the
baselines: the run stops when prob.nfe reaches budget.
"""
import numpy as np


def relevance_scores(X, y, seed):
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(X, y, random_state=seed)
    r = np.argsort(np.argsort(mi)) / max(len(mi) - 1, 1)     # rank-normalised to [0, 1]
    return r


def _nonempty(X, rng):
    for i in np.flatnonzero(~X.any(1)):
        X[i, rng.integers(X.shape[1])] = True
    return X


def hyms_pso(prob, X0, T, rng, rel=None, budget=4000, M=4, cp=1.5, c1=1.5, c2=2.0, c3=1.5,
             wmin=0.4, wmax=0.9, vmax=6.0, ls_per_swarm=2, stall=10, restart_frac=0.5,
             densities=(0.15, 0.3, 0.45, 0.6), rgi=True, vshape=True, mls=True, strs=True,
             accept_equal=True, flip_floor=0.1, guided_p=0.5, fresh_frac=0.5):
    P, D = X0.shape
    m = P // M
    sw = np.repeat(np.arange(M), m)
    if rel is None:
        rel = np.full(D, 0.5)
    # ---- C1: initialisation --------------------------------------------------------------
    if rgi:
        X = np.zeros((P, D), bool)
        for s in range(M):
            kap = densities[s % len(densities)]
            p = np.clip(kap + 0.5 * (rel - 0.5), 0.02, 0.98)
            ids = np.flatnonzero(sw == s)
            X[ids] = rng.random((len(ids), D)) < p
        X = _nonempty(X, rng)
    else:
        X = X0.copy()
    V = np.zeros((P, D)) if vshape else rng.uniform(-vmax, vmax, (P, D))
    f = prob.fit(X)
    pb, pf = X.copy(), f.copy()
    curve = []
    nfes = []

    def leaders():
        G = np.zeros((M, D), bool); gf = np.zeros(M); gi = np.zeros(M, int)
        for s in range(M):
            ids = np.flatnonzero(sw == s)
            j = ids[np.argmax(pf[ids])]
            G[s], gf[s], gi[s] = pb[j], pf[j], j
        return G, gf, gi

    G, gf, gi = leaders()
    best_f, best_x = gf.max(), G[np.argmax(gf)].copy()
    since = 0
    t = 0
    while prob.nfe < budget:
        f_avg = gf.mean()
        fmax, fmin = f.max(), f.min()
        span = max(fmax - fmin, 1e-12)
        for s in range(M):
            ids = np.flatnonzero(sw == s)
            phi = 1.0 if gf[s] > f_avg + 1e-12 else (0.0 if gf[s] < f_avg - 1e-12 else 0.5)
            others = [q for q in range(M) if q != s]
            OG = G[others].mean(0)
            Nb = np.zeros((len(ids), D))
            for k, i in enumerate(ids):
                ring = [ids[(k - 1) % len(ids)], i, ids[(k + 1) % len(ids)]]
                Nb[k] = pb[ring[int(np.argmax(pf[ring]))]]
            Xi = X[ids].astype(float)
            # fitness-rank adaptive inertia: poorer particles keep more momentum (explore)
            w = (wmin + (wmax - wmin) * (fmax - f[ids]) / span)[:, None]
            r0, r1, r2, r3 = (rng.random((len(ids), D)) for _ in range(4))
            V[ids] = (w * V[ids] + cp * r0 * (pb[ids] - Xi)
                      + phi * (c1 * r1 * (G[s] - Xi) + c2 * r2 * (Nb - Xi))
                      + (1 - phi) * c3 * r3 * (OG - Xi))
        V = np.clip(V, -vmax, vmax)
        # ---- C2: transfer -------------------------------------------------------------
        if vshape:
            flip = rng.random((P, D)) < np.abs(np.tanh(V))
            X = X ^ flip
        else:
            X = rng.random((P, D)) < 1.0 / (1.0 + np.exp(-V))
        X = _nonempty(X, rng)
        f = prob.fit(X)
        imp = f > pf
        pb[imp], pf[imp] = X[imp], f[imp]
        G, gf, gi = leaders()
        # ---- C3: memetic local search on each sub-swarm leader -------------------------
        if mls:
            for s in range(M):
                for _ in range(ls_per_swarm):
                    if prob.nfe >= budget:
                        break
                    x = G[s].copy()
                    sel, uns = np.flatnonzero(x), np.flatnonzero(~x)
                    move = rng.integers(3)
                    k = 3 if rng.random() < guided_p else 1      # tournament size (1 = random pick)
                    if move == 0 and len(sel) > 1:            # drop a weakly relevant feature
                        c = rng.choice(sel, min(k, len(sel)), replace=False)
                        x[c[np.argmin(rel[c])]] = False
                    elif move == 1 and len(uns) > 0:          # add a strongly relevant feature
                        c = rng.choice(uns, min(k, len(uns)), replace=False)
                        x[c[np.argmax(rel[c])]] = True
                    elif len(sel) > 0 and len(uns) > 0:       # swap
                        cs = rng.choice(sel, min(k, len(sel)), replace=False)
                        cu = rng.choice(uns, min(k, len(uns)), replace=False)
                        x[cs[np.argmin(rel[cs])]] = False
                        x[cu[np.argmax(rel[cu])]] = True
                    else:
                        x[rng.integers(D)] ^= True
                    if not x.any():
                        continue
                    fx = prob.fit(x[None])[0]
                    j = gi[s]
                    if fx > pf[j] + 1e-12 or (accept_equal and fx >= pf[j] - 1e-12):
                        pb[j], pf[j] = x, fx
                        X[j], f[j] = x, fx
                        G[s], gf[s] = x, fx
        # ---- global best bookkeeping / C4 restart --------------------------------------
        if gf.max() > best_f + 1e-12:
            best_f, best_x = gf.max(), G[np.argmax(gf)].copy()
            since = 0
        else:
            since += 1
        if strs and since >= stall and prob.nfe < budget:
            for s in range(M):
                ids = np.flatnonzero(sw == s)
                worst = ids[np.argsort(pf[ids])[:int(restart_frac * len(ids))]]
                for i in worst:
                    if rng.random() < fresh_frac:              # fresh relevance-guided sample
                        kap = densities[rng.integers(len(densities))]
                        x = rng.random(D) < np.clip(kap + 0.5 * (rel - 0.5), 0.02, 0.98)
                    else:                                       # perturbation of the global best
                        x = best_x ^ (rng.random(D) < max(2.0 / D, flip_floor))
                    if not x.any():
                        x[rng.integers(D)] = True
                    X[i] = x
                    V[i] = 0.0
                    pb[i], pf[i] = x, -1.0       # personal memory reset; filled next iteration
            since = 0
        curve.append(best_f)
        nfes.append(prob.nfe)
        t += 1
    # pad/trim the curve to T points (iteration-equivalents of 40 evaluations) for plotting
    curve = np.array(curve)
    # resample to the baselines' checkpoints: after 80, 120, ..., 4040 evaluations
    cps = 40 + 40 * np.arange(1, 101)
    nf = np.array(nfes)
    res = np.array([curve[max(np.searchsorted(nf, c, side='right') - 1, 0)] for c in cps])
    return best_x, best_f, res, t
