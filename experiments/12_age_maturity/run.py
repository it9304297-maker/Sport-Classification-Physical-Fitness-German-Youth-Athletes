"""Experiment 12: are the key items caused by sport, or by age and maturation?

The 5 sports differ in mean age (canoe 12.7 vs volleyball 16.6 years) and maturity offset
(canoe -0.1 vs volleyball 3.9 years from peak height velocity). Taller or heavier athletes in
one sport may simply be older. Three settings are compared on the same athletes:
  1. raw:      the 12 items as measured
  2. age:      each item adjusted for age and sex
  3. maturity: each item adjusted for maturity offset (Mirwald) and sex
Adjustment = residual of a linear regression of the item on the covariates, fitted on the
training fold only and added back to the training mean (so units stay the same); age, sex and
maturity offset are never model features.
Evaluation as experiment 11: 10 x 5 repeated stratified CV, six models with the experiment 08
hyper-parameters (fixed), XGBoost mean |SHAP| over out-of-fold athletes -> top 3 per pair.
Athletes missing age or maturity offset (3) are excluded from all three settings.

Usage (from the repository root): python experiments/12_age_maturity/run.py
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_13, load_raw  # noqa: E402
from src.lee_models import FEATURES_12, MODEL_NAMES, SPORTS, load_params, repeated_cv  # noqa: E402


class Residualize(BaseEstimator, TransformerMixin):
    """Last n_cov columns are covariates: regress every other column on them, return
    residual + training mean of that column, drop the covariates."""

    def __init__(self, n_cov=2):
        self.n_cov = n_cov

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        F, C = X[:, :-self.n_cov], X[:, -self.n_cov:]
        self.reg_ = LinearRegression().fit(C, F)
        self.mean_ = F.mean(0)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        F, C = X[:, :-self.n_cov], X[:, -self.n_cov:]
        return F - self.reg_.predict(C) + self.mean_


out = HERE / "outputs"
out.mkdir(exist_ok=True)
P = load_params()
df = load_13()
df["maturity_offset"] = load_raw().loc[df.index, "maturity_offset"]
df["sex_male"] = (df.sex == "M").astype(float)
df = df[df.sport.isin(SPORTS)].copy()
n0 = len(df)
df = df.dropna(subset=["age", "maturity_offset"])
print(f"athletes: {n0} -> {len(df)} (excluded {n0 - len(df)} without age or maturity offset)")
desc = df.groupby("sport")[["age", "maturity_offset"]].agg(["mean", "std"]).round(2)
desc.to_csv(out / "age_maturity_by_sport.csv", encoding="utf-8-sig")
print(desc.to_string(), "\n")

SETTINGS = {"raw": (FEATURES_12, None),
            "age": (FEATURES_12 + ["age", "sex_male"], Residualize(2)),
            "maturity": (FEATURES_12 + ["maturity_offset", "sex_male"], Residualize(2))}

acc_rows, shap_rows = [], []
t0 = time.time()
for s, (cols, pre) in SETTINGS.items():
    for a, b in itertools.combinations(SPORTS, 2):
        pair = f"{a} vs {b}"
        dd = df[df.sport.isin([a, b])]
        X, y = dd[cols], (dd.sport == b).astype(int).values
        rows, shp = repeated_cv(X, y, pair, P, pre=pre, features=FEATURES_12)
        for r in rows:
            acc_rows.append(dict(setting=s, n=len(y), **r))
        for rank, (f, v) in enumerate(shp.sort_values(ascending=False).items(), 1):
            shap_rows.append(dict(setting=s, pair=pair, rank=rank, feature=f, mean_abs_shap=round(float(v), 4)))
        print(f"{s:8s} {pair} {time.time() - t0:.0f}s", flush=True)

ORDER = ["raw", "age", "maturity"]
acc = pd.DataFrame(acc_rows)
acc.to_csv(out / "accuracy_by_setting.csv", index=False, encoding="utf-8-sig")
shp = pd.DataFrame(shap_rows)
shp.to_csv(out / "shap_by_setting.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
mean_acc = acc.groupby(["model", "setting"])["mean"].mean().unstack()[ORDER].loc[MODEL_NAMES].round(2)
mean_acc.to_csv(out / "mean_accuracy_by_model.csv", encoding="utf-8-sig")
print("\nMean accuracy over 10 pairs (%), 10x5 repeated CV\n", mean_acc.to_string())
lr = acc[acc.model == "LR"].pivot(index="pair", columns="setting", values="mean")[ORDER]
lr.to_csv(out / "LR_accuracy_by_pair.csv", encoding="utf-8-sig")
print("\nLR accuracy per pair (%)\n", lr.to_string())

top3 = (shp[shp["rank"] <= 3].groupby(["pair", "setting"]).feature.apply(lambda x: ", ".join(x))
        .unstack()[ORDER])
top3.to_csv(out / "shap_top3_by_setting.csv", encoding="utf-8-sig")
print("\nXGBoost SHAP top 3\n", top3.to_string())
cnt = shp[shp["rank"] <= 3].groupby(["feature", "setting"]).size().unstack(fill_value=0)[ORDER]
cnt = cnt.sort_values("raw", ascending=False)
cnt.to_csv(out / "top3_counts_by_setting.csv", encoding="utf-8-sig")
print("\nitems in a top 3 (count over 10 pairs)\n", cnt.to_string())
rk = shp.pivot_table(index="feature", columns="setting", values="rank", aggfunc="mean")[ORDER].round(1)
rk = rk.sort_values("raw")
rk.to_csv(out / "mean_shap_rank_by_setting.csv", encoding="utf-8-sig")
print("\nmean SHAP rank over 10 pairs (1 = most important)\n", rk.to_string())
print(f"\ntotal time {time.time() - t0:.0f}s")
