# HyMS-PSO — code for the revised manuscript (IBMED-D-26-00895)

This folder holds the complete code of the submitted analysis (see `README_original.txt`) and every script added in the revision.

## Data
Place the six UCI cardiac datasets under `/home/claude/data/<folder>/` (folder names are set in `data.py`) and the confirmation datasets under `/home/claude/data2/`
(PMLB `*.tsv.gz` files: saheart, sonar, ionosphere, hepatitis, vehicle, dermatology; datamicroarray `alon.csv`, `golub.csv`, `singh.csv` with a `target` column).
Change the two path constants `ROOT` (data.py) and `R2` (data2.py) for another location.

## Requirements
Python 3.10+, numpy, pandas, scipy, scikit-learn, imbalanced-learn, xgboost, shap, statsmodels, lifelines, matplotlib, python-docx; Node.js with `docx` for the document builders.

## Revision scripts (run in this order)
| Script | Purpose |
|---|---|
| `rev_run.py DS1,DS2 runs nproc` | Main protocol re-run with HF without follow-up time (`HFNT`), admission-time MI (`MIA`), elastic net, stability selection, C5 diagnostics, exact fitness-call counts and test-row indices |
| `rev_extra.py strict|gamma|loso|prep|mia|mih|scal|filt` | Strict budget, γ sensitivity, leave-one-site-out, pre-processing variants, admission-time MI, MI scores, 12,600-feature scalability, embedded selectors |
| `rev_robust.py` | Robustness experiment with HF without follow-up time |
| `rev_surv.py` | Survival analysis: fixed and nested signature, bootstrap CIs, PH tests, calibration |
| `rev_analysis.py` | Dataset-level Friedman / Iman–Davenport / Nemenyi, RM-ANOVA, Wilcoxon–Holm, Nadeau–Bengio tests |
| `rev_numbers.py`, `rev_misc.py`, `build_numbers.py`, `build_text.py` | Numbers and text for the revised tables |
| `rev_edit.py`, `rev_figs_insert.py`, `build_response.py`, `build_response.js` | Revised manuscript (yellow highlights) and response letter |

Seeds are fixed for every split, search and model (split seed = run number). Re-running `rev_run.py` reproduces the dataset means of the submitted analysis exactly for every re-run dataset.
