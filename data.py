"""Dataset loaders for the six cardiac benchmark datasets (raw -> X DataFrame with NaN, y binary)."""
import numpy as np
import pandas as pd

ROOT = "/home/claude/data"

HD_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal"]

MI_COLS = """AGE SEX INF_ANAM STENOK_AN FK_STENOK IBS_POST IBS_NASL GB SIM_GIPERT DLIT_AG ZSN_A
nr_11 nr_01 nr_02 nr_03 nr_04 nr_07 nr_08 np_01 np_04 np_05 np_07 np_08 np_09 np_10
endocr_01 endocr_02 endocr_03 zab_leg_01 zab_leg_02 zab_leg_03 zab_leg_04 zab_leg_06
S_AD_KBRIG D_AD_KBRIG S_AD_ORIT D_AD_ORIT O_L_POST K_SH_POST MP_TP_POST SVT_POST GT_POST
FIB_G_POST ant_im lat_im inf_im post_im IM_PG_P ritm_ecg_p_01 ritm_ecg_p_02 ritm_ecg_p_04
ritm_ecg_p_06 ritm_ecg_p_07 ritm_ecg_p_08 n_r_ecg_p_01 n_r_ecg_p_02 n_r_ecg_p_03 n_r_ecg_p_04
n_r_ecg_p_05 n_r_ecg_p_06 n_r_ecg_p_08 n_r_ecg_p_09 n_r_ecg_p_10 n_p_ecg_p_01 n_p_ecg_p_03
n_p_ecg_p_04 n_p_ecg_p_05 n_p_ecg_p_06 n_p_ecg_p_07 n_p_ecg_p_08 n_p_ecg_p_09 n_p_ecg_p_10
n_p_ecg_p_11 n_p_ecg_p_12 fibr_ter_01 fibr_ter_02 fibr_ter_03 fibr_ter_05 fibr_ter_06
fibr_ter_07 fibr_ter_08 GIPO_K K_BLOOD GIPER_NA NA_BLOOD ALT_BLOOD AST_BLOOD KFK_BLOOD
L_BLOOD ROE TIME_B_S R_AB_1_n R_AB_2_n R_AB_3_n NA_KB NOT_NA_KB LID_KB NITR_S NA_R_1_n
NA_R_2_n NA_R_3_n NOT_NA_1_n NOT_NA_2_n NOT_NA_3_n LID_S_n B_BLOK_S_n ANT_CA_S_n GEPAR_S_n
ASP_S_n TIKL_S_n TRENT_S_n""".split()

MI_OUT = ["FIBR_PREDS", "PREDS_TAH", "JELUD_TAH", "FIBR_JELUD", "A_V_BLOK", "OTEK_LANC",
          "RAZRIV", "DRESSLER", "ZSN", "REC_IM", "P_IM_STEN", "LET_IS"]


def load_uhd():
    parts = []
    for site in ["cleveland", "hungarian", "switzerland", "va"]:
        d = pd.read_csv(f"{ROOT}/bb6b1f48-heartdisease/processed.{site}.data", header=None,
                        na_values="?")
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.columns = HD_COLS + ["num"]
    X = d[HD_COLS].astype(float)
    # physiologically impossible zeros are missing-value markers in the source files
    X.loc[X["chol"] == 0, "chol"] = np.nan
    X.loc[X["trestbps"] == 0, "trestbps"] = np.nan
    y = (d["num"] > 0).astype(int).values
    return X, y


def load_hf():
    d = pd.read_csv(f"{ROOT}/140d5c2c-heartfailureclinicalrecords/heart_failure_clinical_records_dataset.csv")
    y = d["DEATH_EVENT"].astype(int).values
    X = d.drop(columns=["DEATH_EVENT"]).astype(float)
    return X, y


def load_mi():
    d = pd.read_csv(f"{ROOT}/caad6b7c-myocardialinfarctioncomplications/MI.data", header=None,
                    na_values="?")
    assert d.shape[1] == 1 + len(MI_COLS) + len(MI_OUT), d.shape
    d.columns = ["ID"] + MI_COLS + MI_OUT
    X = d[MI_COLS].astype(float)
    y = (d["LET_IS"] > 0).astype(int).values
    return X, y


def _spect(prefix, folder, nfeat, stem):
    parts = [pd.read_csv(f"{ROOT}/{folder}/{prefix}.{s}", header=None) for s in ["train", "test"]]
    d = pd.concat(parts, ignore_index=True)
    y = d[0].astype(int).values
    X = d.drop(columns=[0]).astype(float)
    X.columns = [f"{stem}{i}" for i in range(1, nfeat + 1)]
    return X, y


def load_spect():
    return _spect("SPECT", "1799deb9-spectheart", 22, "F")


def load_spectf():
    X, y = _spect("SPECTF", "78667545-spectfheart", 44, "F")
    names = []
    for i in range(1, 23):
        names += [f"F{i}R", f"F{i}S"]
    X.columns = names
    return X, y


def load_stl():
    d = pd.read_csv(f"{ROOT}/adbe7448-statlogheart/heart.dat", header=None, sep=r"\s+")
    X = d.iloc[:, :13].astype(float)
    X.columns = HD_COLS
    y = (d.iloc[:, 13] == 2).astype(int).values
    return X, y


DATASETS = {
    "UHD": load_uhd,
    "HF": load_hf,
    "MI": load_mi,
    "SPT": load_spect,
    "SPTF": load_spectf,
    "STL": load_stl,
}

FULLNAME = {
    "UHD": "UCI Heart Disease (four sites)",
    "HF": "Heart Failure Clinical Records",
    "MI": "Myocardial Infarction Complications",
    "SPT": "SPECT Heart",
    "SPTF": "SPECTF Heart",
    "STL": "Statlog Heart",
}


def feature_types(X):
    """binary -> constant fill, nominal (<=10 integer levels) -> mode, numeric -> mean."""
    types = {}
    for c in X.columns:
        v = X[c].dropna().unique()
        if len(v) <= 2 and set(np.round(v, 6)).issubset({0.0, 1.0}):
            types[c] = "binary"
        elif len(v) <= 10 and np.all(np.mod(v, 1) == 0):
            types[c] = "nominal"
        else:
            types[c] = "numeric"
    return types


class Preprocessor:
    """Imputation (constant / mode / mean) + min-max scaling, fitted on training rows only."""

    def fit(self, X):
        self.types = feature_types(X)
        self.fill = {}
        for c, t in self.types.items():
            col = X[c].dropna()
            if t == "binary":
                self.fill[c] = 0.0
            elif t == "nominal":
                self.fill[c] = col.mode().iloc[0] if len(col) else 0.0
            else:
                self.fill[c] = col.mean() if len(col) else 0.0
        Xf = X.fillna(self.fill)
        self.mn = Xf.min().values
        rng = Xf.max().values - self.mn
        rng[rng == 0] = 1.0
        self.rng = rng
        return self

    def transform(self, X):
        Xf = X.fillna(self.fill).values.astype(float)
        return np.clip((Xf - self.mn) / self.rng, -0.5, 1.5)
