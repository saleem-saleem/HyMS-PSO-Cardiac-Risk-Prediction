MI_DESC = {"AGE": "age", "SEX": "sex", "ZSN_A": "history of chronic heart failure", "STENOK_AN": "angina history",
           "FK_STENOK": "angina functional class", "IBS_POST": "coronary heart disease in the weeks before admission", "GB": "essential hypertension",
           "SIM_GIPERT": "symptomatic hypertension", "DLIT_AG": "duration of hypertension", "INF_ANAM": "number of previous MIs",
           "S_AD_ORIT": "systolic BP in ICU", "D_AD_ORIT": "diastolic BP in ICU", "S_AD_KBRIG": "systolic BP by emergency team",
           "D_AD_KBRIG": "diastolic BP by emergency team", "K_SH_POST": "cardiogenic shock at admission",
           "O_L_POST": "pulmonary oedema at admission", "MP_TP_POST": "paroxysmal AF at admission",
           "ant_im": "anterior MI", "lat_im": "lateral MI", "inf_im": "inferior MI", "post_im": "posterior MI",
           "L_BLOOD": "white blood cell count", "ROE": "ESR", "TIME_B_S": "time from onset to hospital",
           "K_BLOOD": "serum potassium", "NA_BLOOD": "serum sodium", "AST_BLOOD": "AST", "ALT_BLOOD": "ALT",
           "R_AB_1_n": "pain relapse, day 1", "R_AB_2_n": "pain relapse, day 2", "R_AB_3_n": "pain relapse, day 3",
           "NA_R_1_n": "opioids in ICU, day 1", "NA_R_2_n": "opioids, day 2", "NA_R_3_n": "opioids, day 3",
           "NOT_NA_1_n": "NSAIDs in ICU, day 1", "NOT_NA_2_n": "NSAIDs, day 2", "NOT_NA_3_n": "NSAIDs, day 3",
           "LID_S_n": "lidocaine in ICU", "B_BLOK_S_n": "beta-blockers in ICU", "ANT_CA_S_n": "calcium blockers in ICU",
           "GEPAR_S_n": "heparin in ICU", "ASP_S_n": "aspirin in ICU", "TIKL_S_n": "ticlopidine in ICU",
           "TRENT_S_n": "trental in ICU", "NITR_S": "liquid nitrates in ICU", "NA_KB": "opioids by emergency team",
           "NOT_NA_KB": "NSAIDs by emergency team", "LID_KB": "lidocaine by emergency team",
           "IM_PG_P": "right-ventricular MI", "SVT_POST": "paroxysmal SVT", "GT_POST": "paroxysmal VT",
           "FIB_G_POST": "ventricular fibrillation", "zab_leg_01": "chronic bronchitis", "zab_leg_02": "obstructive bronchitis",
           "zab_leg_03": "bronchial asthma", "zab_leg_04": "chronic pneumonia", "zab_leg_06": "pulmonary tuberculosis",
           "endocr_01": "diabetes mellitus", "endocr_02": "obesity", "endocr_03": "thyrotoxicosis",
           "GIPO_K": "hypokalaemia", "GIPER_NA": "hypernatraemia", "KFK_BLOOD": "CPK", "IBS_NASL": "hereditary CHD",
           "fibr_ter_01": "thrombolysis (Fibrinolysin)", "fibr_ter_02": "thrombolysis (Streptase)",
           "fibr_ter_03": "thrombolysis (Celiase)", "fibr_ter_05": "thrombolysis (Streptodecase)",
           "fibr_ter_06": "thrombolysis (Urokinase)", "fibr_ter_07": "thrombolysis (Alteplase)",
           "fibr_ter_08": "thrombolysis (other)", "nr_11": "history of arrhythmia", "nr_01": "history of premature atrial contractions", "nr_02": "history of premature ventricular contractions", "nr_03": "history of paroxysmal atrial fibrillation", "nr_04": "history of persistent atrial fibrillation", "nr_07": "history of ventricular fibrillation", "nr_08": "history of ventricular tachycardia"}
HD_DESC = {"age": "age", "sex": "sex", "cp": "chest-pain type", "trestbps": "resting blood pressure", "chol": "serum cholesterol",
           "fbs": "fasting blood sugar > 120 mg/dl", "restecg": "resting ECG", "thalach": "maximum heart rate",
           "exang": "exercise-induced angina", "oldpeak": "ST depression", "slope": "slope of peak ST segment",
           "ca": "number of major vessels", "thal": "thallium scan result"}
HF_DESC = {"age": "age", "anaemia": "anaemia", "creatinine_phosphokinase": "CPK", "diabetes": "diabetes",
           "ejection_fraction": "ejection fraction", "high_blood_pressure": "hypertension", "platelets": "platelets",
           "serum_creatinine": "serum creatinine", "serum_sodium": "serum sodium", "sex": "sex", "smoking": "smoking",
           "time": "follow-up time"}


SAH_DESC = {"Sbp": "systolic blood pressure", "Tobacco": "cumulative tobacco use", "Ldl": "LDL cholesterol",
            "Adiposity": "adiposity", "Famhist": "family history of heart disease", "Typea": "type-A behaviour score",
            "Obesity": "body-mass index", "Alcohol": "current alcohol use", "Age": "age"}


def desc(d, f):
    if d in ("UHD", "STL"):
        return f"{f} ({HD_DESC.get(f, f)})"
    if d == "HF":
        return f"{f} ({HF_DESC.get(f, f)})"
    if d == "MI":
        return f"{f} ({MI_DESC[f]})" if f in MI_DESC else f
    if d == "SAH":
        return f"{f} ({SAH_DESC.get(f, f)})"
    if d == "SPTF":
        return f"{f} (ROI {f[1:-1]}, {'rest' if f.endswith('R') else 'stress'})"
    return f"{f} (ROI partial diagnosis {f[1:]})"



