"""Final Methodology section for HyMS-PSO (two-stage design)."""
import pickle
import numpy as np
from content_helpers import Doc
from data2 import CONF, CONF_NAME

S = pickle.load(open("/home/claude/exp/dsum.pkl", "rb"))   # from dataset_summary.py
dsum = S["dsum"].set_index("ds")
DS = ["UHD", "HF", "MI", "SPT", "SPTF", "STL"]
AB = {d: f"Ɗ{d}" for d in DS}
FM = "/home/claude/exp/figs_method"
doc = Doc()


def sub(a, b): return {"sub": [a, b]}
def sup(a, b): return {"sup": [a, b]}
def ss(a, b, c): return {"subsup": [a, b, c]}
def frac(a, b): return {"frac": [a, b]}


doc.h1("3 Methodology")
doc.p("This section presents HyMS-PSO (Hybrid Memetic Multi-Swarm Particle Swarm Optimisation), a wrapper feature "
      "selection method for cardiac risk prediction. HyMS-PSO builds on multi-swarm binary PSO, in which several "
      "sub-swarms search in parallel and exchange information. It changes the parts of this scheme that limit the "
      "search on larger feature spaces, adds a local refinement step, and adds a final re-scoring step that reduces "
      "selection bias. The study follows a two-stage design. Six cardiac datasets form the development set, on which "
      "the method was designed and its settings were fixed. Eleven further benchmark datasets form the confirmation "
      "set. They were not used in any design decision and were analysed once, with all settings fixed in advance.")
doc.p(f"{doc.F('framework')} summarises the complete framework. All steps inside the dashed box use the training "
      f"part only. The test part is used once, at the end.")
doc.figure("framework", f"{FM}/fig_framework.png",
           "Overall framework. Pre-processing, relevance scoring, SMOTE, the HyMS-PSO search and model training "
           "use the training part only; the test part is used once for the final evaluation.", 6.0)

# ------------------------------------------------------------------ 3.1 datasets
doc.h2("3.1 Datasets")
doc.p(f"The development set consists of six public cardiac datasets from the UCI Machine Learning Repository "
      f"({doc.T('ds')}). They differ in size, dimensionality, missingness and class balance.")
rows = []
desc = {"UHD": "Cleveland, Hungarian, Switzerland and Long Beach VA records pooled; target num > 0",
        "HF": "Death during follow-up (DEATH_EVENT)",
        "MI": "Lethal outcome (LET_IS > 0) from admission and early in-hospital attributes",
        "SPT": "Binary partial diagnoses from SPECT images; train and test files merged",
        "SPTF": "Rest and stress region counts from SPECT images; train and test files merged",
        "STL": "Presence of heart disease"}
for i, d in enumerate(DS):
    r = dsum.loc[d]
    rows.append([str(i + 1), r["name"], AB[d], str(r.D), str(r.n), f"{r.pos} / {r.neg}", f"{r.miss:.2f}", desc[d]])
doc.table("ds", "Development set: six cardiac datasets.",
          [["No.", "Dataset", "Abbr.", "Feat.", "Inst.", "Positive / Negative", "Missing (%)", "Target and note"]],
          rows, [4, 17, 7, 6, 7, 11, 8, 40], font=16)
doc.p(f"{AB['UHD']} and {AB['MI']} contain missing values ({dsum.loc['UHD','miss']:.1f}% and {dsum.loc['MI','miss']:.1f}% of "
      f"cells). In {AB['UHD']}, zero values of serum cholesterol and resting blood pressure are physiologically "
      f"impossible and were treated as missing. {AB['MI']}, {AB['SPT']}, {AB['SPTF']} and {AB['HF']} are imbalanced, "
      f"with imbalance ratios between {dsum.loc[['HF','MI','SPT','SPTF'],'ir'].min():.2f} and "
      f"{dsum.loc[['HF','MI','SPT','SPTF'],'ir'].max():.2f}.")

crow = []
cinfo = {"SAH": "Coronary heart disease; cardiac, not used in development", "SON": "Sonar signals, mine vs rock",
         "ION": "Radar returns, good vs bad", "WDBC": "Breast cancer, malignant vs benign", "HEP": "Hepatitis survival",
         "WINE": "Three cultivars (multi-class)", "VEH": "Four vehicle types (multi-class)",
         "DERM": "Six skin diseases (multi-class)", "COLON": "Gene expression, tumour vs normal",
         "LEUK": "Gene expression, ALL vs AML", "PROS": "Gene expression, tumour vs normal"}
for i, d in enumerate(CONF):
    X, y = CONF[d]()
    cnt = np.bincount(y)
    crow.append([str(i + 1), CONF_NAME[d], f"Ɗ{d}", str(X.shape[1]), str(X.shape[0]), str(len(cnt)),
                 " / ".join(str(c) for c in cnt), cinfo[d]])
doc.p(f"The confirmation set consists of eleven benchmark datasets ({doc.T('conf')}). It includes one further cardiac "
      f"dataset (South African Heart Disease), seven classic UCI benchmarks of which three are multi-class, and three "
      f"gene-expression datasets with 2,000 to 12,600 features. The gene-expression sets test the method on feature "
      f"spaces far larger than those of the development set. The UCI benchmarks were taken from the Penn Machine "
      f"Learning Benchmarks collection and scikit-learn, and the gene-expression sets from the datamicroarray "
      f"collection.")
doc.table("conf", "Confirmation set: eleven benchmark datasets, analysed once with all settings fixed.",
          [["No.", "Dataset", "Abbr.", "Feat.", "Inst.", "Classes", "Class sizes", "Task"]],
          crow, [4, 22, 8, 7, 6, 7, 14, 32], font=16)

# ------------------------------------------------------------------ 3.2 protocol
doc.h2("3.2 Leakage-free pre-processing and evaluation protocol")
doc.p("Optimistic results in feature selection studies often come from information leakage. Leakage occurs when "
      "imputation, scaling, oversampling or the feature search sees records that are later used for testing. The "
      "protocol below prevents this.")
doc.bullet("**Outer split.** For each run r = 1, …, 10, the data are split into a stratified training part (70%) and "
           "test part (30%) with seed r. All methods use the same ten splits, so their results are paired.")
doc.bullet("**Imputation and scaling.** Feature types are inferred from the training part. Missing binary values are "
           "filled with 0, nominal values with the training mode and numeric values with the training mean. Min–max "
           "scaling is then fitted on the training part and applied to both parts.")
doc.bullet("**Inner validation.** Inside the search, a candidate subset is scored by stratified five-fold "
           "cross-validation on the training part, repeated twice with different fold assignments. SMOTE (k = 5, or "
           "fewer neighbours for very small classes) is applied to the training folds only. Validation folds keep their "
           "original class balance.")
doc.bullet("**Final evaluation.** The selected subset is used to train four classifiers on the SMOTE-balanced training "
           "part. Each model is evaluated once on the test part.")
doc.p("Feature relevance scores used by HyMS-PSO (Section 3.5.4) are also computed on the training part only.")

# ------------------------------------------------------------------ 3.3 problem
doc.h2("3.3 Problem formulation")
doc.p("A candidate solution is a binary vector over the D original features. A value of 1 means that the feature is "
      "selected.")
doc.eq("enc", [sub("x", "i"), "=", {"round": [sub("x", "i1"), ",", sub("x", "i2"), ",", "…", ",", sub("x", "iD")]},
               ",   ", sub("x", "id"), "∈", {"curly": ["0", ",", "1"]}, ",   ", sub("S", "i"), "=",
               {"curly": ["d", ":", sub("x", "id"), "=", "1"]}])
doc.p(f"The quality of a subset is measured by the multiobjective fitness of {doc.E('fit')}. It rewards balanced "
      f"accuracy and penalises subset size.")
doc.eq("fit", ["F", {"round": [sub("x", "i")]}, "=", "γ", "·", sub("BAcc", "CV"), {"round": [sub("x", "i")]}, "+",
               {"round": ["1", "−", "γ"]}, {"round": ["1", "−", frac(["|", sub("S", "i"), "|"], ["D"])]}])
doc.p(f"Here BAcc~CV~ is the inner cross-validation balanced accuracy of a k-NN classifier (k = 5) trained on the "
      f"selected features ({doc.E('acc_cv')}), and γ = 0.9. Balanced accuracy is used instead of plain accuracy, "
      f"because plain accuracy rewards subsets that favour the majority class (Section 3.4).")
doc.eq("acc_cv", [sub("BAcc", "CV"), {"round": [sub("x", "i")]}, "=", frac(["1"], ["R", "·", "C"]),
                  {"sum": ["r=1", "R", [{"sum": ["c=1", "C", [frac([ss("TP", "c", "(r)"), {"round": [sub("x", "i")]}], [sub("n", "c")])]]}]]}])
doc.p("TP~c~^(r)^ is the number of training records of class c that are correctly classified when they appear in a "
      "validation fold of repetition r, n~c~ is the number of training records of class c, C is the number of classes "
      "and R = 2 is the number of repetitions of the five-fold partition. The same fitness, evaluator and partitions are "
      "used by every compared optimiser. An empty subset receives fitness 0. Fitness values are cached, so a subset is scored once even "
      "if it is visited again. Every call, including cached ones, counts towards the evaluation budget.")

# ------------------------------------------------------------------ 3.4 weaknesses
doc.h2("3.4 Limitations of binary multi-swarm PSO wrappers that motivate the design")
doc.p(f"A conventional multi-swarm binary PSO wrapper uses a sigmoid transfer function, a uniform random start, swarm "
      f"moves only and an accuracy-based fitness. These choices work on small feature spaces, but they limit the search "
      f"when the number of features grows and they can favour the majority class on imbalanced data. On the larger "
      f"development datasets, {AB['SPTF']} (44 features) and {AB['MI']} (111 features), such a scheme can stall "
      f"early. A stronger search alone is also not enough: in the development pilot (Section 3.6), the search "
      f"components with an accuracy-based fitness reached a high inner fitness but a lower balanced accuracy on held-out "
      f"data (variant V0). Seven limitations were addressed in total. {doc.T('weak')} links each one "
      f"to the part of HyMS-PSO that addresses it.")
weak = [
    ["W1", "S-shaped (sigmoid) transfer. A bit is resampled at every iteration with probability sigmoid(v). When v is "
           "near 0 the bit is random; when v reaches its bound the bit is frozen.",
     "Random drift around good subsets; frozen bits stop refinement on large feature spaces.",
     "C2: V-shaped transfer with a flip rule (Section 3.5.3)"],
    ["W2", "No local refinement. Improvement relies only on swarm moves.",
     "Small, targeted changes to good subsets are rare; methods that change a few bits at a time, such as GA and ABC, can search more finely.",
     "C3: relevance-guided memetic local search (Section 3.5.5)"],
    ["W3", "Uniform random initialisation with an expected density of 50%.",
     "The search starts near D/2 features (about 55 on ƊMI) and rarely moves far from that size.",
     "C1: relevance-guided, density-stratified initialisation (Section 3.5.4)"],
    ["W4", "No recovery from stagnation. Once all leaders agree, the swarm has no source of new information.",
     "Flat convergence curves early in the search on the larger feature spaces.",
     "C4: stagnation-triggered partial restart (Section 3.5.6)"],
    ["W5", "No personal-best term, and an inertia rule that gives the largest momentum to the best particles.",
     "Good particles keep moving away from good regions; individual memory is lost.",
     "Personal-best term and fitness-rank adaptive inertia (Section 3.5.2)"],
    ["W6", "Accuracy-based fitness on imbalanced data.",
     "On ƊMI (16% positive) a strong search can drift to subsets that predict the majority class (pilot variant V0).",
     "Balanced-accuracy fitness, Eqs. (2)–(3)"],
    ["W7", "Selection bias: the best fitness found on one fixed CV partition is optimistic, and the harder the search, "
           "the larger the bias.",
     "Higher inner fitness does not translate into higher accuracy on held-out data.",
     "Two-fold repeated inner CV and C5: elite re-scoring on an independent partition (Section 3.5.7)"],
]
doc.table("weak", "Limitations of the conventional binary multi-swarm PSO wrapper and the corresponding components of HyMS-PSO.",
          [["ID", "Limitation", "Effect", "Remedy in HyMS-PSO"]], weak, [5, 38, 32, 25], font=16)

# ------------------------------------------------------------------ 3.5 HyMS-PSO
doc.h2("3.5 Proposed method: HyMS-PSO")
doc.p(f"HyMS-PSO uses a population of P = 40 particles divided into M = 4 sub-swarms of m = 10 particles. Each "
      f"particle i holds a binary position x~i~, a real velocity v~i~ and a personal best pb~i~ with fitness F(pb~i~). "
      f"The best personal best in sub-swarm s is its leader L~s~. {doc.F('flow')} shows one iteration of the method, "
      f"and Algorithm 1 gives the pseudocode.")
doc.figure("flow", f"{FM}/fig_hyms_flow.png",
           "Flow of HyMS-PSO. C1–C5 mark the five proposed components; the remaining steps follow the multi-swarm PSO scheme.",
           4.9)

doc.h3("3.5.1 Multi-swarm social learning")
doc.p(f"Sub-swarms exchange information through a migration factor. Let F̄ be the mean leader fitness over "
      f"the M sub-swarms. The migration factor of sub-swarm s is given by {doc.E('phi')}.")
doc.eq("phi", [sub("Φ", "s"), "=", {"curly": ["1 if F(", sub("L", "s"), ") > F̄;   0.5 if F(", sub("L", "s"),
                                              ") = F̄;   0 if F(", sub("L", "s"), ") < F̄"]}])
doc.p(f"A sub-swarm that is better than average (Φ~s~ = 1) learns from its own leader and from the ring neighbourhood "
      f"of each particle. A weaker sub-swarm (Φ~s~ = 0) learns from the mean leader of the other sub-swarms "
      f"({doc.E('other')}). The ring neighbourhood N~i~ is the best personal best among particle i and its two "
      f"neighbours inside the same sub-swarm.")
doc.eq("other", [sub("Ō", "s"), "=", frac(["1"], ["M", "−", "1"]), {"sum": ["q≠s", "", [sub("L", "q")]]}])

doc.h3("3.5.2 Velocity update and adaptive inertia")
doc.p(f"The velocity rule combines a personal-best term with the multi-swarm terms. The velocity of particle i in dimension d is "
      f"updated by {doc.E('vel')}.")
doc.eq("vel", [ss("v", "id", "t+1"), "=", sub("ω", "i"), ss("v", "id", "t"), "+", sub("c", "p"), sub("r", "0"),
               {"round": [sub("pb", "id"), "−", sub("x", "id")]}, "+", sub("Φ", "s"),
               {"square": [sub("c", "1"), sub("r", "1"), {"round": [sub("L", "sd"), "−", sub("x", "id")]}, "+",
                           sub("c", "2"), sub("r", "2"), {"round": [sub("N", "id"), "−", sub("x", "id")]}]}, "+",
               {"round": ["1", "−", sub("Φ", "s")]}, sub("c", "3"), sub("r", "3"),
               {"round": [sub("Ō", "sd"), "−", sub("x", "id")]}])
doc.p("Here r~0~, …, r~3~ are uniform random numbers in [0, 1], drawn per dimension, and c~p~ = 1.5, c~1~ = 1.5, "
      "c~2~ = 2.0 and c~3~ = 1.5. Velocities are limited to [−v~max~, v~max~] with v~max~ = 6. In some adaptive rules, the best "
      "particles receive the largest inertia. HyMS-PSO does the opposite. The inertia of each particle depends on its "
      f"rank in the current population ({doc.E('inertia')}).")
doc.eq("inertia", [sub("ω", "i"), "=", sub("ω", "min"), "+", {"round": [sub("ω", "max"), "−", sub("ω", "min")]},
                   frac([sub("F", "max"), "−", "F(", sub("x", "i"), ")"], [sub("F", "max"), "−", sub("F", "min")])])
doc.p("F~max~ and F~min~ are the best and worst current fitness values, ω~min~ = 0.4 and ω~max~ = 0.9. Poor particles "
      "keep more momentum and continue to explore. Good particles slow down and stay near promising subsets.")

doc.h3("3.5.3 V-shaped transfer and flip rule (C2)")
doc.p(f"Standard binary PSO maps the velocity to a probability with the sigmoid function and resamples every bit at every iteration. "
      f"HyMS-PSO uses the V-shaped function of {doc.E('vshape')} and changes a bit only when it is asked to flip "
      f"({doc.E('flip')}).")
doc.eq("vshape", ["T", {"round": [sub("v", "id")]}, "=", "|", "tanh", {"round": [sub("v", "id")]}, "|"])
doc.eq("flip", [ss("x", "id", "t+1"), "=", {"curly": ["1", "−", ss("x", "id", "t"), "  if  rand < T(", ss("v", "id", "t+1"),
                                                        ");    ", ss("x", "id", "t"), "  otherwise"]}])
doc.p("With this rule, a velocity close to zero keeps the bit unchanged instead of making it random. A large velocity "
      "of either sign makes a flip likely. When a particle agrees with all its attractors, the attraction terms of "
      f"{doc.E('vel')} vanish, the velocity decays and the particle stays in place. This gives stable exploitation "
      "around good subsets and removes the random drift and the bit freezing of the sigmoid rule. Velocities start at "
      "zero.")

doc.h3("3.5.4 Relevance-guided, density-stratified initialisation (C1)")
doc.p(f"The relevance of each feature to the class label is estimated by mutual information on the training part. The "
      f"scores are converted to ranks and scaled to [0, 1] ({doc.E('rel')}), which makes them robust to the scale of "
      f"mutual information.")
doc.eq("rel", [sub("ρ", "j"), "=", frac(["rank", {"round": ["I", {"round": [sub("f", "j"), ";", "y"]}]}, "−", "1"],
                                         ["D", "−", "1"]), ",   j = 1, …, D"])
doc.p(f"Each sub-swarm starts at a different expected subset size. Sub-swarm s has a target density κ~s~ ∈ "
      f"{{0.25, 0.40, 0.55, 0.70}}. Bit j of a particle in sub-swarm s is set to 1 with the probability of "
      f"{doc.E('init')}.")
doc.eq("init", [sub("p", "sj"), "=", "clip", {"round": [sub("κ", "s"), "+", "0.5", {"round": [sub("ρ", "j"), "−", "0.5"]},
                                                        ",", "0.02", ",", "0.98"]}])
doc.p("Relevant features therefore appear more often, but every feature keeps a chance of being selected. The four "
      "densities spread the initial population over small, medium and large subsets, instead of concentrating it "
      "around D/2 as a uniform random start does.")

doc.h3("3.5.5 Relevance-guided memetic local search (C3)")
doc.p("After each swarm move, HyMS-PSO refines the leader of every sub-swarm with two local moves. Each move is one of "
      "three operators, chosen with equal probability:")
doc.bullet("**Drop:** remove one selected feature. The candidate with the lowest relevance among three randomly drawn "
           "selected features is removed.")
doc.bullet("**Add:** insert one unselected feature. The candidate with the highest relevance among three randomly drawn "
           "unselected features is added.")
doc.bullet("**Swap:** apply a drop and an add together.")
doc.p(f"With probability 0.5 the tournament size is reduced from three to one, so the operator picks a random feature. "
      f"This keeps the search from following the relevance ranking too strictly, since mutual information ignores "
      f"interactions between features. The new subset x′ replaces the leader if it is at least as fit "
      f"({doc.E('ls')}). Accepting equal fitness lets the search move along plateaus, which are common because many "
      f"subsets give the same cross-validation accuracy.")
doc.eq("ls", [sub("L", "s"), "←", "x′", "   if   F(x′) ≥ F(", sub("L", "s"), ")"])
doc.p("The local search costs eight evaluations per iteration (two per sub-swarm). These evaluations count towards the "
      "same budget as the swarm moves.")

doc.h3("3.5.6 Stagnation-triggered partial restart (C4)")
doc.p(f"If the global best L^*^ has not improved for 10 consecutive iterations, the worse half of every sub-swarm is "
      f"re-initialised. Each restarted particle is, with equal probability, either a fresh relevance-guided sample "
      f"drawn with {doc.E('init')} at a random density, or a perturbation of the global best ({doc.E('restart')}). "
      f"Restarted particles get zero velocity and a new personal memory. The better half of each sub-swarm, and "
      f"therefore every leader, is kept.")
doc.eq("restart", [sub("x", "i"), "=", "L*", "⊕", "m", ",   ", sub("m", "d"), "~", "Bernoulli",
                   {"round": ["max", {"round": ["2/D", ",", "0.1"]}]}])
doc.p("The fresh samples bring new regions into the search. The perturbed samples search the neighbourhood of the best "
      "subset more widely than the one-bit moves of the local search.")

doc.h3("3.5.7 Elite re-scoring on an independent partition (C5)")
doc.p(f"The subset with the highest fitness is the one that fits the chosen validation folds best. Part of its advantage "
      f"is therefore luck, and the advantage grows with the strength of the search. HyMS-PSO reduces this selection bias "
      f"in a final step. It keeps an archive of all evaluated subsets and takes the five distinct subsets with the highest "
      f"fitness. Each of them is scored again with {doc.E('fit')}, but on a second, independent pair of five-fold "
      f"partitions of the training part. The subset with the highest re-scored fitness is returned ({doc.E('c5')}).")
doc.eq("c5", [ss("S", "", "*"), "=", "arg", sub("max", "x ∈ E"), sub("F", "ind"), {"round": ["x"]}])
doc.p("E is the set of the five best subsets found during the search and F~ind~ is the fitness computed on the "
      "independent partitions. The re-scoring costs five evaluations, which are taken from the common budget.")

doc.h3("3.5.8 Budget, termination and complexity")
doc.p("Every compared optimiser receives the same budget of 4,040 fitness evaluations, which equals the initial "
      "population of 40 plus 100 iterations of 40 evaluations. HyMS-PSO spends 48 evaluations per iteration (40 swarm "
      "moves and 8 local moves), so it performs about 83 iterations; its search stops after 4,035 evaluations, and the "
      "last five are used by C5. The main cost is the fitness evaluation. One k-NN "
      "evaluation costs O(K·n~val~·n~tr~·|S|) operations, where n~val~ and n~tr~ are the fold sizes. The overhead of "
      "HyMS-PSO per iteration is O(P·D) for the swarm update and O(D) for each local move, which is negligible "
      "compared with the evaluations. The relevance scores are computed once, in O(n·D).")
alg = [
    dict(t="**Input:** training part (X, y); population P = 40; sub-swarms M = 4; budget B = 4,040; γ = 0.9"),
    dict(t="**Output:** selected feature subset S^*^"),
    dict(t="Compute relevance ranks ρ~j~ by mutual information on (X, y)  ▹ Eq. (7)"),
    dict(t="Build inner 5-fold CV with SMOTE on training folds; define F(·)  ▹ Eqs. (2)–(3)"),
    dict(t="**for** s = 1 to M **do** initialise m particles of sub-swarm s with density κ~s~  ▹ C1, Eq. (8)"),
    dict(t="Set v = 0; evaluate F; set personal bests pb~i~ and leaders L~s~; L^*^ ← best leader; stall ← 0"),
    dict(t="**while** evaluations < B − 5 **do**"),
    dict(t="Compute F̄, Φ~s~ for every sub-swarm and ω~i~ for every particle  ▹ Eqs. (4), (7)", ind=1),
    dict(t="**for** each particle i **do** update v~i~ by Eq. (6) and clamp to [−v~max~, v~max~]", ind=1),
    dict(t="Flip bits with probability |tanh(v~id~)|; repair empty subsets  ▹ C2", ind=1),
    dict(t="Evaluate all particles; update pb~i~ and L~s~", ind=1),
    dict(t="**for** s = 1 to M **do** apply two drop/add/swap moves to L~s~; accept if F(x′) ≥ F(L~s~)  ▹ C3", ind=1),
    dict(t="**if** the best leader improves L^*^ **then** update L^*^; stall ← 0 **else** stall ← stall + 1", ind=1),
    dict(t="**if** stall = 10 **then** restart the worse half of each sub-swarm; stall ← 0  ▹ C4", ind=1),
    dict(t="**end while**"),
    dict(t="Re-score the five best archived subsets on an independent 2 × 5-fold partition; S^*^ ← best  ▹ C5"),
    dict(t="**return** S^*^"),
]
doc.algo("hyms", "HyMS-PSO for wrapper feature selection.", alg)
# fix equation references inside the pseudocode to actual numbers
eqn = doc.eref
alg_fixed = []
for ln in doc.blocks[-1]["lines"]:
    t = ln["t"].replace("Eq. (7)  ▹", "").replace("▹ Eq. (7)", f"▹ Eq. ({eqn['rel']})")
    t = t.replace("Eqs. (2)–(3)", f"Eqs. ({eqn['fit']})–({eqn['acc_cv']})").replace("Eq. (8)", f"Eq. ({eqn['init']})")
    t = t.replace("Eqs. (4), (7)", f"Eqs. ({eqn['phi']}), ({eqn['inertia']})").replace("by Eq. (6)", f"by Eq. ({eqn['vel']})")
    alg_fixed.append(dict(ln, t=t))
doc.blocks[-1]["lines"] = alg_fixed

# ------------------------------------------------------------------ 3.6 settings
doc.h2("3.6 Parameter setting and development pilot")
doc.p("The settings of the search components were fixed in a first pilot on a separate split (seed 0) of the "
      "development datasets, using only the inner fitness on the training part. That pilot covered the velocity bound "
      "(4 or 6), the number of local moves per sub-swarm (1, 2 or 3), acceptance of equal fitness, the restart "
      "trigger (5 or 10 iterations) and the share of fresh samples at restart (0 or 0.5).")
PIL = pickle.load(open("/home/claude/exp/results_v2/pilot_summary.pkl", "rb"))
VN = {"V0_acc_1x5": "V0: C1–C4 with accuracy fitness, 1 × 5-fold", "V1_bacc_1x5": "V1: balanced-accuracy fitness, 1 × 5-fold",
      "V2_bacc_2x5": "V2: as V1, 2 × 5-fold", "V3_+C5": "V3: as V2, with C5", "V4_+C5_dens": "V4: as V3, densities 0.25–0.70"}
doc.p(f"A second pilot chose the fitness and the remaining design options. It was designed to measure generalisation "
      f"without touching any test part. The training part of the seed-0 split was divided again into a search part (70%) "
      f"and a development-validation part (30%). Each variant searched on the search part, and the selected subsets "
      f"were scored by the mean balanced accuracy of the four classifiers on the development-validation part. "
      f"{doc.T('pilot')} reports the results. The variant with the highest mean was fixed before any main experiment. The seed-0 split and the ten evaluation splits are drawn from the same records, so the development results are not fully independent of these choices. The confirmation datasets, which played no part in the pilot, guard against this.")
prow = []
for v in VN:
    prow.append([VN[v]] + [f"{100 * PIL[d][v]:.2f}" for d in DS] + [f"{100 * np.mean([PIL[d][v] for d in DS]):.2f}"])
best_v = max(VN, key=lambda v: np.mean([PIL[d][v] for d in DS]))
prow = [[dict(t=c, b=(r[0] == VN[best_v])) if j else dict(t=c, b=(r[0] == VN[best_v])) for j, c in enumerate(r)] for r in prow]
doc.table("pilot", "Development pilot: mean balanced accuracy (%) of the four classifiers on the development-validation "
          "part (no test data used). Bold marks the selected variant.",
          [["Variant"] + [AB[d] for d in DS] + ["Mean"]], prow, [34] + [9] * 7, font=15)
doc.p(f"The change from accuracy to balanced accuracy in the fitness gives the clearest gain (V0 → V1, "
      f"{100 * (np.mean([PIL[d]['V1_bacc_1x5'] for d in DS]) - np.mean([PIL[d]['V0_acc_1x5'] for d in DS])):+.2f} points), "
      f"mainly on {AB['SPT']} and {AB['MI']}. The further options change the mean by less than half a point, so their "
      f"effect is small and within the noise of a single split. Variant V4 had the highest mean and was fixed for all "
      f"main experiments, including the confirmation set. {doc.T('param')} lists all final values.")
prm = [["Population P / sub-swarms M / size m", "40 / 4 / 10", "Common multi-swarm setting"],
       ["Coefficients c~p~, c~1~, c~2~, c~3~", "1.5, 1.5, 2.0, 1.5", "Standard PSO values"],
       ["Inertia ω~min~, ω~max~", "0.4, 0.9", "Fitness-rank rule, Eq. (" + str(doc.eref['inertia']) + ")"],
       ["Velocity bound v~max~", "6", "Pilot: 4, 6"],
       ["Transfer function", "|tanh(v)| with flip rule", "C2"],
       ["Initial densities κ~s~", "0.25, 0.40, 0.55, 0.70", "C1; development pilot"],
       ["Local moves per sub-swarm and iteration", "2", "Pilot: 1, 2, 3; C3"],
       ["Local-search tournament size", "3 (random pick with probability 0.5)", "C3"],
       ["Accept equal fitness in local search", "Yes", "Pilot: yes, no"],
       ["Restart trigger / restarted share", "10 iterations / 50% of each sub-swarm", "Pilot: 5, 10; C4"],
       ["Fresh samples at restart / flip rate", "50% / max(2/D, 0.1)", "Pilot: 0, 0.5; C4"],
       ["Fitness", "Balanced accuracy, 2 × 5-fold inner CV, γ = 0.9", "Development pilot; same for all optimisers"],
       ["Elite re-scoring (C5)", "Top 5 subsets, independent 2 × 5-fold partition", "Development pilot"],
       ["Evaluation budget", "4,040 fitness calls (4,035 search + 5 re-scoring)", "Same for all optimisers"]]
doc.table("param", "Parameter settings of HyMS-PSO.", [["Parameter", "Value", "Note"]], prm, [40, 32, 28], font=17)

# ------------------------------------------------------------------ 3.7 baselines
doc.h2("3.7 Compared methods and classifiers")
doc.p("HyMS-PSO is compared with eight wrapper optimisers: binary PSO (BPSO), BPSO with "
      "mutation (MBPSO), IDE-PSO, neighbourhood PSO (NPSO), multi-swarm cooperative PSO (MCPSO), genetic algorithm (GA), "
      "sine cosine algorithm (SCA) and artificial bee colony (ABC). All wrappers use the same fitness function, "
      "evaluator, splits and budget. The baselines start from a shared random population with 50% expected density, "
      "and each uses the settings recommended in its original paper. HyMS-PSO generates its own initial population by "
      "C1, which is part of the proposed method; the ablation study also runs HyMS-PSO from the shared population.")
doc.p("The selected subsets are tested with four classifiers: SVM (RBF kernel, C = 1), k-NN (k = 5), decision tree "
      "(CART) and random forest (100 trees). Eight models trained on all features serve as non-selection baselines: "
      "logistic regression, Gaussian naive Bayes, k-NN, SVM, decision tree, random forest, XGBoost and a multilayer "
      "perceptron. Three non-evolutionary selectors are also included: a mutual-information filter and recursive "
      "feature elimination with RF, both set to the subset size found by HyMS-PSO, and L1-regularised logistic "
      "regression (LASSO).")

# ------------------------------------------------------------------ 3.8 metrics
doc.h2("3.8 Evaluation metrics")
doc.p("TP, TN, FP and FN denote true positives, true negatives, false positives and false negatives on the test part. "
      "For binary tasks the positive class is the disease, death, lethal-outcome or minority class. The following metrics "
      "are reported. For the three multi-class datasets, precision, sensitivity, specificity and F1 are macro-averaged "
      "over classes, and the AUC is the macro one-versus-rest AUC.")
doc.eq("m_acc", ["Acc", "=", frac(["TP", "+", "TN"], ["TP", "+", "TN", "+", "FP", "+", "FN"]), ",    ",
                 "Prec", "=", frac(["TP"], ["TP", "+", "FP"])])
doc.eq("m_sens", ["Sens", "=", frac(["TP"], ["TP", "+", "FN"]), ",    ", "Spec", "=", frac(["TN"], ["TN", "+", "FP"]),
                  ",    ", "F1", "=", frac(["2", "·", "Prec", "·", "Sens"], ["Prec", "+", "Sens"])])
doc.eq("m_bacc", ["BAcc", "=", frac(["Sens", "+", "Spec"], ["2"])])
doc.eq("m_mcc", ["MCC", "=", frac(["TP", "·", "TN", "−", "FP", "·", "FN"],
                                   [{"sup": [{"round": ["(TP+FP)(TP+FN)(TN+FP)(TN+FN)"]}, "1/2"]}])])
doc.eq("m_kappa", ["κ", "=", frac([sub("p", "o"), "−", sub("p", "e")], ["1", "−", sub("p", "e")])])
doc.p("In the κ formula, p~o~ is the observed agreement (accuracy) and p~e~ the agreement expected by chance. The area "
      "under the ROC curve (AUC) is computed from the classifier scores. Balanced accuracy and MCC are emphasised for "
      "the imbalanced datasets, because accuracy can be high when the minority class is missed. The number of selected "
      "features, the best inner fitness and the search time are also recorded.")

# ------------------------------------------------------------------ 3.9 statistics
doc.h2("3.9 Statistical analysis")
doc.p("Each comparison uses 40 paired values per dataset (ten runs × four classifiers) obtained on identical splits. "
      "The Shapiro–Wilk test checks the normality of the paired differences. The paired t-test is reported for "
      "continuity with earlier work, and the Wilcoxon signed-rank test is used as the main test because normality often "
      "fails. P-values are adjusted for the multiple comparisons per dataset with the Holm procedure. The effect size is "
      f"Cliff's δ ({doc.E('cliff')}), interpreted as negligible (|δ| < 0.147), small (< 0.33), medium (< 0.474) or large.")
doc.eq("cliff", ["δ", "=", frac(["#", {"round": [sub("a", "i"), ">", sub("b", "j")]}, "−", "#",
                                  {"round": [sub("a", "i"), "<", sub("b", "j")]}], [sub("n", "a"), sub("n", "b")])])
doc.p(f"To compare all methods at once, the Friedman test ranks them within each block (dataset × classifier for "
      f"accuracy; dataset × run for fitness). The Nemenyi post-hoc test then uses the critical difference of "
      f"{doc.E('cd')}, where k is the number of methods, N the number of blocks and q~α~ the critical value of the "
      f"studentised range statistic at α = 0.05.")
doc.eq("cd", ["CD", "=", sub("q", "α"), {"sup": [{"round": [frac(["k", "(", "k", "+", "1", ")"], ["6", "N"])]}, "1/2"]}])

# ------------------------------------------------------------------ 3.10 ablation & SHAP
doc.h2("3.10 Ablation, sensitivity and explanation")
doc.p("Five ablated variants measure the contribution of each new component: H1 without C1 (shared random start), H2 "
      "with the standard sigmoid transfer instead of C2, H3 without the local search C3, H4 without the restart C4 and "
      "H5 without the elite re-scoring C5. All variants use the same splits, seeds, fitness and budget as the full "
      "method, on both the development and the confirmation sets.")
doc.p("Model decisions are explained with SHAP (SHapley Additive exPlanations). For each dataset, a random forest is "
      "trained on the HyMS-PSO subset of the run with the median test balanced accuracy of the random forest, and the TreeExplainer computes the "
      "contribution of each feature to the predicted probability of the positive class for every test record. The "
      "SHAP ranking of the reduced model is compared with that of a random forest trained on all features. The "
      "selection frequency of each feature over the ten runs measures the stability of the selection. SHAP is reported for "
      "the six cardiac datasets of the development set and for the cardiac dataset of the confirmation set.")
doc.h2("3.11 Further analyses")
doc.p(f"**Selection stability.** The stability of a selector over the ten runs is measured with the index of Nogueira "
      f"et al. ({doc.E('stab')}), where M is the number of runs, D the number of features, s~d~^2^ the unbiased variance "
      f"of the selection of feature d over the runs and k̄ the mean subset size. A value of 1 means identical subsets "
      f"in every run.")
doc.eq("stab", ["Φ", "=", "1", "−", frac([frac(["1"], ["D"]), {"sum": ["d=1", "D", [ss("s", "d", "2")]]}],
                                       [frac(["k̄"], ["D"]), {"round": ["1", "−", frac(["k̄"], ["D"])]}])])
doc.p("**Generalisation, calibration and model size.** For each split, the four classifiers are trained on the HyMS-PSO "
      "subset and on all features, and their balanced accuracy is measured on the training part and on the test part. "
      "The calibration of the random-forest probabilities is assessed with reliability curves (eight quantile bins) "
      "and the Brier score on the pooled test predictions. Model size is measured by the number of stored parameters "
      "(support vectors and coefficients for the SVM, stored training values for k-NN, two values per node for the "
      "trees) and by the memory of the stored model. Confusion matrices are pooled over the ten test parts.")
doc.p("**Repeated-measures ANOVA.** As a parametric counterpart of the Friedman test, a one-way repeated-measures ANOVA "
      "compares the nine wrappers with the blocks of the Friedman test as subjects. The effect size is the partial "
      "η². A two-way ANOVA on run-level values (method, dataset, classifier and method × dataset) is also reported.")
doc.p("**Robustness.** Three data defects are injected into the five cardiac datasets with fewer than 50 features: "
      "missing values (10%, 20% or 30% of all cells set to missing completely at random before the split, then imputed "
      "as in Section 3.2), class imbalance (75%, 50% or 25% of the positive training records kept) and label noise (5%, "
      "10% or 20% of the training labels flipped). Test labels are never changed. HyMS-PSO, the three strongest baselines "
      "(GA, ABC and BPSO) and the all-feature models are run five times per setting with the protocol above.")
doc.p("**Scalability.** Synthetic binary datasets with 200 records, 10 informative features and D = 50, 100, 250, 500, "
      "1,000, 2,000 or 5,000 features are generated (class ratio 65:35, 2% label noise), and the informative columns are "
      "hidden by a random permutation. HyMS-PSO, GA, ABC and BPSO are run three times per size with the same budget. "
      "The search time, the peak memory of the search (Python tracemalloc), the subset size, the share of informative "
      "features found and the test balanced accuracy are recorded.")
doc.p("**Survival analysis.** On the heart failure dataset, which records the follow-up time and death, HyMS-PSO is run "
      "again on the ten splits without the follow-up time, because this variable is known only in hindsight. Variables "
      "selected in at least half of the runs form the HyMS-PSO signature. Univariate Cox models are fitted for every "
      "clinical variable (continuous variables per standard deviation), and a multivariate Cox model is fitted for the "
      "signature. Discrimination is measured by Harrell's C-index with five-fold cross-validation repeated ten times. "
      "Patients are split into high- and low-risk groups at the median of the cross-validated risk score and compared "
      "with Kaplan–Meier curves and the log-rank test. Time-dependent ROC curves (cases: deaths up to time t; controls: "
      "patients followed beyond t) and calibration plots (risk quintiles against Kaplan–Meier survival) are computed at "
      "one, three and six months, because the follow-up of this cohort ends at about nine months. A nomogram is drawn "
      "from the multivariate signature model.")
doc.p("All experiments were implemented in Python 3 with scikit-learn, imbalanced-learn, XGBoost, SHAP, statsmodels and lifelines, and run on a "
      "single CPU core per search. Random seeds were fixed for every split, search and model so that the results can "
      "be reproduced.")
doc.save("/home/claude/exp/method2.json")
print("method: eqs", len(doc.eref), "tables", doc.tn, "figs", doc.fn)
