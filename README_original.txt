HyMS-PSO experiments - code

Order of use:
  1. python3 dataset_summary.py                  dataset summary for the Methodology tables
  2. python3 pilot_v2.py                         development pilot (seed-0 split)
  3. python3 run_v2.py DS1,DS2 [runs] [nproc]    main runs -> results_v2/{ds}_r{run}.pkl
       development:  UHD,HF,MI,SPT,SPTF,STL
       confirmation: SAH,SON,ION,WDBC,HEP,WINE,VEH,DERM,COLON,LEUK,PROS
  4. python3 analysis3.py                        statistics -> stats3_{dev,conf,all}.pkl
  5. python3 figs3.py dev ; python3 figs3.py conf ; python3 figs3.py all
  6. python3 shap_run3.py                        SHAP analysis
  7. python3 extra_run.py [nproc]                train/test accuracy, confusion matrices, calibration,
                                                 model size, selection stability, evaluations to best
  8. python3 anova_run.py                        repeated-measures and two-way ANOVA
  9. python3 robust_run.py [nproc]               robustness (missing values, imbalance, label noise)
 10. python3 scal_run.py [nproc]                 scalability stress test (synthetic data)
 11. python3 hf_survival.py ; python3 figs_surv.py   survival analysis on the heart failure cohort
 12. python3 figs4.py                            additional figures
 13. python3 write_supp.py  ; node build_doc.js content_supp.json Supplementary.docx
     python3 write_main2.py ; node build_doc.js content_main.json Results.docx
     python3 write_method2.py ; node build_doc.js method2.json Methodology.docx
     (write_supp.py must run before write_main2.py, which reads the supplementary numbering)

Requirements: Python 3, numpy, pandas, scipy, scikit-learn, imbalanced-learn, xgboost, shap, statsmodels,
lifelines, matplotlib; Node.js with the docx package.
Note: run_v2.metrics() stores class-0 specificity for binary tasks; analysis3.py recovers the true
specificity as 2*BAcc - Recall.
