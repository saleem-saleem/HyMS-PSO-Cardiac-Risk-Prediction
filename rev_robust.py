"""Robustness experiment repeated with the heart failure data without the follow-up time (HFNT)."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import rev_run as V
import robust_run as RB

RB.ALL = V.ALL
RB.OUT = "/home/claude/exp/results_rob_rev"
os.makedirs(RB.OUT, exist_ok=True)
RB.DSS = ["UHD", "HFNT", "SPT", "SPTF", "STL"]

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    jobs = [(d, c, l, r) for d in RB.DSS for c in RB.COND for l in RB.COND[c] for r in RB.RUNS]
    jobs += [(d, "clean", 0.0, r) for d in RB.DSS for r in RB.RUNS]
    jobs.sort(key=lambda j: (j[3], j[0]))
    with Pool(nproc) as p:
        list(p.imap_unordered(RB.job, jobs, chunksize=1))
