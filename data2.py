"""Confirmation datasets (never used during development)."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine

R2 = "/home/claude/data2"


def _pmlb(name):
    d = pd.read_csv(f"{R2}/{name}.tsv.gz", sep="\t")
    y = d.pop("target")
    return d.astype(float), pd.factorize(y, sort=True)[0]


def _csv(name):
    d = pd.read_csv(f"{R2}/{name}.csv")
    y = d.pop("target")
    d.columns = [f"g{c}" for c in d.columns]
    return d.astype(float), pd.factorize(y, sort=True)[0]


def load_wdbc():
    b = load_breast_cancer(as_frame=True)
    return b.data.astype(float), (1 - b.target.values)      # 1 = malignant


def load_wine_():
    w = load_wine(as_frame=True)
    return w.data.astype(float), w.target.values


CONF = {
    "SAH": lambda: _pmlb("saheart"),
    "SON": lambda: _pmlb("sonar"),
    "ION": lambda: _pmlb("ionosphere"),
    "WDBC": load_wdbc,
    "HEP": lambda: (lambda X, y: (X, 1 - y))(*_pmlb("hepatitis")),   # 1 = died
    "WINE": load_wine_,
    "VEH": lambda: _pmlb("vehicle"),
    "DERM": lambda: _pmlb("dermatology"),
    "COLON": lambda: _csv("alon"),
    "LEUK": lambda: _csv("golub"),
    "PROS": lambda: _csv("singh"),
}
CONF_NAME = {"SAH": "South African Heart Disease", "SON": "Sonar", "ION": "Ionosphere",
             "WDBC": "Wisconsin Diagnostic Breast Cancer", "HEP": "Hepatitis", "WINE": "Wine",
             "VEH": "Vehicle Silhouettes", "DERM": "Dermatology", "COLON": "Colon cancer (Alon)",
             "LEUK": "Leukaemia ALL/AML (Golub)", "PROS": "Prostate cancer (Singh)"}
