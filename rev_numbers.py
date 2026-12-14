"""Numbers for the revised tables and text (heart failure without follow-up time, C5 diagnostics,
budget accounting, test cost, subgroups, embedded selectors, model size). Output: rev_numbers.pkl + printout."""
import os, pickle, warnings
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score, brier_score_loss
import run_v2 as R
import rev_run as V

warnings.filterwarnings("ignore")
RES = "/home/claude/exp/results_rev"
MT = ["MT1", "MT2", "MT3", "MT4", "MT5", "MT6", "MT7", "MT8", "HYMS"]
CLFS = ["SVM", "KNN", "DT", "RF"]
DSR = ["UHD", "HFNT", "HF", "SPT", "SPTF", "STL", "SAH", "SON", "ION", "WDBC", "HEP", "WINE", "VEH", "DERM", "COLON", "MI"]


def load(ds):
    out = [pickle.load(open(f"{RES}/{ds}_r{r}.pkl", "rb")) for r in range(1, 11) if os.path.exists(f"{RES}/{ds}_r{r}.pkl")]
    return out if len(out) == 10 else None


def mb(e, cl=CLFS):
    return float(np.mean([e[c]["BAcc"] for c in cl]))


N = {}
A = {ds: load(ds) for ds in DSR}
A = {k: v for k, v in A.items() if v is not None}
# ---------------- Table 15 / 16 / 19 rows for HFNT (and HF for reference)
for ds in ["HFNT", "HF"]:
    Rr = A[ds]
    best = max(CLFS, key=lambda c: np.mean([r["fs"]["HYMS"]["eval"][c]["BAcc"] for r in Rr]))
    g = lambda k: float(np.mean([r["fs"]["HYMS"]["eval"][best][k] for r in Rr]))
    bacc, rec = g("BAcc"), g("Rec")
    N[f"t15_{ds}"] = dict(clf=best, Acc=g("Acc"), Sens=rec, Spec=2 * bacc - rec, F1=g("F1"), AUC=g("AUC"), MCC=g("MCC"),
                          Err=1 - g("Acc"), BAcc=bacc)
    tr = np.mean([mb(r["fs"]["HYMS"]["train_eval"]) for r in Rr]); te = np.mean([mb(r["fs"]["HYMS"]["eval"]) for r in Rr])
    tra = np.mean([mb(r["base_train"]) for r in Rr]); tea = np.mean([mb(r["base"], CLFS) for r in Rr])
    br_h = np.mean([brier_score_loss(r["yte"], r["fs"]["HYMS"]["eval"]["RF"]["scores"]) for r in Rr])
    br_a = np.mean([brier_score_loss(r["yte"], r["base"]["RF"]["scores"]) for r in Rr])
    N[f"t16_{ds}"] = dict(train=tr, test=te, gap=tr - te, gap_all=tra - tea, brier_h=br_h, brier_a=br_a)
    t19 = dict(hyms=te, hyms_n=np.mean([r["fs"]["HYMS"]["nsel"] for r in Rr]), allf=tea, D=Rr[0]["D"])
    for f in ["MI-Filter", "RFE-RF", "LASSO", "ENET", "STABSEL"]:
        t19[f] = np.mean([mb(r["filt"][f]["eval"]) for r in Rr]); t19[f + "_n"] = np.mean([r["filt"][f]["nsel"] for r in Rr])
    bm = {m: np.mean([r["base"][m]["BAcc"] for r in Rr]) for m in ["LR", "NB", "KNN", "SVM", "DT", "RF", "XGB", "MLP"]}
    t19["best"] = max(bm, key=bm.get); t19["best_v"] = bm[t19["best"]]
    N[f"t19_{ds}"] = t19
# ---------------- embedded selectors on every re-run dataset (Table 27)
emb = []
for ds, Rr in A.items():
    row = dict(ds=ds, hyms=np.mean([mb(r["fs"]["HYMS"]["eval"]) for r in Rr]), hyms_n=np.mean([r["fs"]["HYMS"]["nsel"] for r in Rr]))
    for f in ["LASSO", "ENET", "STABSEL"]:
        row[f] = np.mean([mb(r["filt"][f]["eval"]) for r in Rr]); row[f + "_n"] = np.mean([r["filt"][f]["nsel"] for r in Rr])
    row["l1_ratio"] = np.mean([r["filt"]["ENET"]["l1_ratio"] for r in Rr])
    emb.append(row)
N["emb"] = pd.DataFrame(emb)
# ---------------- C5 diagnostics and budget accounting (HyMS-PSO main runs)
c5 = []
for ds, Rr in A.items():
    for r in Rr:
        h = r["fs"]["HYMS"]
        c5.append(dict(ds=ds, run=r["run"], nfe=h["nfe_search"], iters=h["iters"], changed=bool((h["mask"] != h["pre_mask"]).any()),
                       test_post=mb(h["eval"]), test_pre=mb(h["pre_eval"]), inner_post=h["score_inner"], inner_pre=h["pre_score_inner"],
                       ind_post=h["score_ind"], ind_pre=h["pre_score_ind"], c5_time=h.get("c5_time", np.nan), t_total=h["time"],
                       nsel_post=h["nsel"], nsel_pre=int(h["pre_mask"].sum())))
        for m in MT[:-1]:
            pass
N["c5"] = pd.DataFrame(c5)
N["nfe_base"] = sorted({r["fs"][m]["nfe"] for Rr in A.values() for r in Rr for m in MT[:-1]})
# ---------------- ablation means per dataset (for Table 20 with HFNT)
abl = []
for ds, Rr in A.items():
    for v in ["FULL", "H1_no_RGI", "H2_no_VTF", "H3_no_MLS", "H4_no_STR", "H5_no_C5"]:
        vals = [mb(r["fs"]["HYMS"]["eval"]) if v == "FULL" else mb(r["abl"][v]["eval"]) for r in Rr]
        sz = [r["fs"]["HYMS"]["nsel"] if v == "FULL" else r["abl"][v]["nsel"] for r in Rr]
        abl.append(dict(ds=ds, var=v, bacc=np.mean(vals) * 100, size=np.mean(sz), vals=np.array(vals) * 100))
N["abl"] = pd.DataFrame(abl)
# ---------------- search time: HyMS vs median competitor
tm = []
for ds, Rr in A.items():
    th = np.mean([r["fs"]["HYMS"]["time"] for r in Rr]); to = np.median([np.mean([r["fs"][m]["time"] for r in Rr]) for m in MT[:-1]])
    tm.append(dict(ds=ds, hyms=th, med=to, ratio=th / to))
N["time"] = pd.DataFrame(tm)
# ---------------- clinical test cost (UCI heart disease; Turney 1995 group-discounted costs, Canadian dollars)
FULLC = dict(age=1, sex=1, cp=1, trestbps=1, chol=7.27, fbs=5.20, restecg=15.50, thalach=102.90, exang=87.30,
             oldpeak=87.30, slope=87.30, ca=100.90, thal=102.90)
DISC = dict(age=1, sex=1, cp=1, trestbps=1, chol=5.17, fbs=3.10, restecg=15.50, thalach=1.0, exang=1.0, oldpeak=1.0,
            slope=1.0, ca=100.90, thal=1.0)
GRP = dict(chol="A", fbs="A", thalach="B", thal="B", exang="C", oldpeak="C", slope="C")


def cost(feats):
    tot, seen = 0.0, set()
    for f in sorted(feats, key=lambda f: -FULLC[f]):
        g = GRP.get(f)
        if g and g in seen:
            tot += DISC[f]
        else:
            tot += FULLC[f]
            if g: seen.add(g)
    return tot


cst = []
for ds in ["UHD", "STL"]:
    Rr = A[ds]; names = Rr[0]["names"]
    for m in MT + ["LASSO", "ALL"]:
        cs = []
        for r in Rr:
            mask = (np.ones(len(names), bool) if m == "ALL" else r["filt"]["LASSO"]["mask"] if m == "LASSO" else r["fs"][m]["mask"])
            cs.append(cost([n for n, k in zip(names, mask) if k]))
        cst.append(dict(ds=ds, method=m, cost=np.mean(cs), sd=np.std(cs, ddof=1),
                        bacc=100 * np.mean([mb(r["fs"][m]["eval"]) if m in MT else (mb(r["filt"]["LASSO"]["eval"]) if m == "LASSO" else mb(r["base"], CLFS)) for r in Rr])))
N["cost"] = pd.DataFrame(cst)
# ---------------- subgroups (pooled test predictions over ten runs; four classifiers averaged)
import data as Dm
Xu, yu = Dm.DATASETS["UHD"](); site = np.repeat(["Cleveland", "Hungarian", "Switzerland", "VA Long Beach"], [303, 294, 123, 200])
Xh, yh = V.ALL["HFNT"]()
sub = []


def sens_spec(y, p):
    return recall_score(y, p, zero_division=0), recall_score(1 - y, 1 - p, zero_division=0)


for ds, X, y, groups in [("UHD", Xu, yu, {"site": site, "sex": np.where(Xu["sex"].values == 1, "male", "female"),
                                          "age": np.where(Xu["age"].values >= 55, ">= 55", "< 55")}),
                         ("HFNT", Xh, yh, {"sex": np.where(Xh["sex"].values == 1, "male", "female"),
                                           "age": np.where(Xh["age"].values >= 65, ">= 65", "< 65")})]:
    Rr = A[ds]
    for gname, g in groups.items():
        for lev in np.unique(g):
            rows = {"HYMS": [], "ALL": []}
            for r in Rr:
                idx = r["te_idx"]; sel = g[idx] == lev
                if sel.sum() == 0: continue
                yt = r["yte"][sel]
                for c in CLFS:
                    ph = r["fs"]["HYMS"]["pred"][c][sel]
                    sc = r["base"][c]["scores"][sel]
                    pa = (sc > 0).astype(int) if c == "SVM" else (sc > 0.5).astype(int)
                    for tag, p in [("HYMS", ph), ("ALL", pa)]:
                        if len(np.unique(yt)) == 2:
                            se, sp = sens_spec(yt, p)
                            rows[tag].append((se, sp))
            for tag in rows:
                if rows[tag]:
                    a = np.array(rows[tag])
                    sub.append(dict(ds=ds, group=gname, level=lev, model=tag, n=int((g == lev).sum()),
                                    pos=int(y[g == lev].sum()), sens=a[:, 0].mean(), spec=a[:, 1].mean(),
                                    bacc=a.mean()))
N["sub"] = pd.DataFrame(sub)
# ---------------- site predictability in UHD (can the site be identified from the 13 variables?)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
pp = Dm.Preprocessor().fit(Xu); Z = pp.transform(Xu)
N["site_acc"] = float(cross_val_score(RandomForestClassifier(200, random_state=0), Z, site, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                      scoring="balanced_accuracy").mean())
N["site_chol_missing"] = {s: float(Xu["chol"][site == s].isna().mean()) for s in np.unique(site)}
N["site_prev"] = {s: float(yu[site == s].mean()) for s in np.unique(site)}
# ---------------- feature reduction (HyMS) by group
pickle.dump(N, open("/home/claude/exp/rev_numbers.pkl", "wb"))
pd.set_option("display.width", 200)
for k in ["t15_HFNT", "t16_HFNT", "t19_HFNT", "t15_HF", "t16_HF", "t19_HF"]:
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in N[k].items()})
print(N["emb"].round(2).to_string())
c = N["c5"]
print("nfe HyMS search:", c.nfe.value_counts().to_dict(), "baseline nfe:", N["nfe_base"])
print("C5 changed subset in %d of %d runs" % (c.changed.sum(), len(c)))
print("mean test pre/post C5: %.4f %.4f; inner pre/post %.4f %.4f; ind pre/post %.4f %.4f" % (c.test_pre.mean(), c.test_post.mean(), c.inner_pre.mean(), c.inner_post.mean(), c.ind_pre.mean(), c.ind_post.mean()))
print("gap inner-test pre %.4f post %.4f" % ((c.inner_pre - c.test_pre).mean(), (c.inner_post - c.test_post).mean()))
print("C5 time share median %.4f, mean C5 time %.4f s" % ((c.c5_time / c.t_total).median(), c.c5_time.mean()))
print(N["time"].round(2).to_string())
print(N["cost"].round(2).to_string())
print(N["sub"].round(3).to_string())
print("site balanced acc", N["site_acc"], N["site_chol_missing"], N["site_prev"])
