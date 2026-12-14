"""SHAP analysis for the final protocol: RF trained on the HyMS-PSO subset (representative run = median RF BAcc)
and an all-feature RF reference. Cardiac development datasets plus the South African Heart confirmation set."""
import os, sys, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from run_v2 import prepare
from figstyle import setup, save

setup()
OUT = "/home/claude/exp/results_v2"
FIG = "/home/claude/exp/figs3/shap"
os.makedirs(FIG, exist_ok=True)
S = pickle.load(open("/home/claude/exp/stats3_all.pkl", "rb"))
L = S["L"]
DSS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["UHD", "HF", "MI", "SPT", "SPTF", "STL", "SAH"]
res_all = {}
for ds in DSS:
    sub = L[(L.ds == ds) & (L.method == "HYMS") & (L.clf == "RF")].sort_values("BAcc")
    run = int(sub.iloc[len(sub) // 2].run)
    res = pickle.load(open(f"{OUT}/{ds}_r{run}.pkl", "rb"))
    mask = res["fs"]["HYMS"]["mask"]
    A, ytr, As, ys, B, yte, names = prepare(ds, run)
    names = np.array(names)
    out = {}
    for tag, m in [("hy", mask), ("af", np.ones(len(names), bool))]:
        rf = RandomForestClassifier(n_estimators=100, random_state=run, n_jobs=1).fit(As[:, m], ys)
        sv = shap.TreeExplainer(rf).shap_values(B[:, m])
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
        imp = pd.Series(np.abs(sv).mean(0), index=names[m]).sort_values(ascending=False)
        out[tag] = dict(imp=imp, bacc=float(balanced_accuracy_score(yte, rf.predict(B[:, m]))))
        if tag == "hy":
            nd = min(12, int(m.sum()))
            plt.figure()
            shap.summary_plot(sv, B[:, m], feature_names=list(names[m]), show=False, max_display=nd,
                              plot_size=(6.4, 0.42 * nd + 1.4), color_bar_label="Feature value (scaled)")
            plt.gca().set_xlabel("SHAP value (impact on predicted probability of the positive class)")
            save(plt.gcf(), f"{FIG}/fig_shap_{ds}.png")
            out.update(sv=sv, X=B[:, m], names=list(names[m]))
    out["run"] = run
    k = min(5, len(out["hy"]["imp"]))
    out["k"] = k
    out["overlap"] = len(set(out["hy"]["imp"].index[:k]) & set(out["af"]["imp"].index[:k]))
    # share of total |SHAP| held by the top-3 features of the selected model
    v = out["hy"]["imp"].values
    out["top3_share"] = float(v[:3].sum() / v.sum()) if v.sum() > 0 else np.nan
    res_all[ds] = out
    print(ds, "run", run, "nsel", int(mask.sum()), out["hy"]["imp"].head(5).round(4).to_dict(),
          "overlap", out["overlap"], "bacc hy/af %.3f/%.3f" % (out["hy"]["bacc"], out["af"]["bacc"]), flush=True)
pickle.dump(res_all, open("/home/claude/exp/shap3.pkl", "wb"))
