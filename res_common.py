"""Shared data views and text helpers for the Results and Supplementary writers."""
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from content_helpers import Doc
from descs import desc

LD = lambda p: pickle.load(open(p, "rb"))
SD, SC, SA = LD("/home/claude/exp/stats3_dev.pkl"), LD("/home/claude/exp/stats3_conf.pkl"), LD("/home/claude/exp/stats3_all.pkl")
FD, FC = LD("/home/claude/exp/figout3_dev.pkl"), LD("/home/claude/exp/figout3_conf.pkl")
SH = LD("/home/claude/exp/shap3.pkl")
MT, MLBL, CLFS = SD["MT"], SD["MLBL"], SD["CLFS"]
P_ = "HYMS"
COMP = MT[:-1]
FIG = "/home/claude/exp/figs3"
AB = lambda d: f"Ɗ{d}"


def pv(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
def pfmt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
def ms(m, s, d=2): return f"{m:.{d}f}\n± {s:.{d}f}"
def sg(x, d=2): return f"{0:.{d}f}" if abs(x) < 0.5 * 10 ** -d else f"{x:+.{d}f}".replace("-", "−")
def lbl(m): return "HyMS-PSO" if m == P_ else MLBL[m]
def hdr(m): return "HyMS-PSO" if m == P_ else f"{m}\n{MLBL[m]}"
def lst(items):
    items = list(items)
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
def rank_of(r): return sorted(r, key=r.get).index(P_) + 1
def ordinal(n): return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
                        8: "eighth", 9: "ninth", 10: "tenth"}[n]
def cap(t): return t[:1].upper() + t[1:]
NUM = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten", 11: "eleven", 12: "twelve"}
def num(n): return NUM.get(n, str(n))


class View:
    """Convenience accessors for one stats pickle."""
    def __init__(self, S):
        self.S = S
        self.DS = S["DS"]
        self.L = S["L"]
        self.F = self.L[self.L.method.isin(MT)]
        self.dsum = S["dsum"].set_index("ds")
        self.D = self.dsum.D.to_dict()
        g = self.F.groupby(["ds", "clf", "method"]).BAcc
        self.bm = g.mean().unstack()[MT]
        self.bs = g.std().unstack()[MT]
        self.bds = self.F.groupby(["ds", "method"]).BAcc.mean().unstack()[MT].reindex(self.DS)
        self.bds_sd = self.F[self.F.clf == "SVM"].groupby(["ds", "method"]).BAcc.std().unstack()[MT].reindex(self.DS)
        self.ads = self.F.groupby(["ds", "method"]).Acc.mean().unstack()[MT].reindex(self.DS)
        self.mcc = self.F.groupby(["ds", "method"]).MCC.mean().unstack()[MT].reindex(self.DS)
        ns = S["nsel"]
        self.ns = ns.pivot_table(index="ds", columns="method", values="mean")[MT].reindex(self.DS)
        self.ns_sd = ns.pivot_table(index="ds", columns="method", values="std")[MT].reindex(self.DS)
        self.fit = S["fit_s"].xs("mean", axis=1, level=1)[MT].reindex(self.DS)
        self.fit_sd = S["fit_s"].xs("std", axis=1, level=1)[MT].reindex(self.DS)
        self.tim = S["time"].pivot_table(index="ds", columns="method", values="time")[MT].reindex(self.DS)
        self.red = 100 * (1 - self.ns[P_] / pd.Series(self.D).reindex(self.DS))


VD, VC, VA = View(SD), View(SC), View(SA)


def shapiro_count(V):
    n_non, n_tot = 0, 0
    for d in V.DS:
        a = V.F[(V.F.ds == d) & (V.F.method == P_)].sort_values(["clf", "run"]).BAcc.values
        for m in COMP:
            b = V.F[(V.F.ds == d) & (V.F.method == m)].sort_values(["clf", "run"]).BAcc.values
            x = a - b
            if np.ptp(x) > 1e-9:
                n_tot += 1
                n_non += int(stats.shapiro(x).pvalue < 0.05)
    return n_non, n_tot
