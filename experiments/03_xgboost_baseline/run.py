"""Experiment 03: preliminary Lee-style pairwise classification with XGBoost (no tuning).

Six largest sports -> 15 pairs. Uses the 17 original fitness/anthropometric columns
(left and right kept separate); this is the run reported as preliminary analysis in the proposal.
Experiments from 04 on use the 13 study features.

Usage (from the repository root): python experiments/03_xgboost_baseline/run.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_raw  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)

FEATS = ["height_cm", "sitting_height", "body_mass", "BMI", "T_test", "grip_R", "grip_L", "Bourban", "CMJ",
         "DJ", "DJ_PI", "YBT_R_ant", "YBT_R_pm", "YBT_R_pl", "YBT_L_ant", "YBT_L_pm", "YBT_L_pl"]
ORDER = ["handball", "soccer", "judo", "swimming", "canoe", "volleyball"]
MIN_COVER = 0.5      # keep a feature only if >= 50% of athletes in BOTH sports have it
MAIN_SEED = 42
SEEDS = range(1, 31)  # stability check
XGB_PARAMS = dict(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                  eval_metric="logloss")

df = load_raw()
df = df[df.sport.isin(ORDER)]


def run_pair(a, b, seed, want_shap=False):
    d = df[df.sport.isin([a, b])]
    feats = [f for f in FEATS if all(d.loc[d.sport == s, f].notna().mean() >= MIN_COVER for s in (a, b))]
    y = (d.sport == b).astype(int).values          # positive class = second sport
    X = d[feats]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    med = Xtr.median()                              # impute with training medians only
    Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr)  # SMOTE on training data only
    model = XGBClassifier(random_state=seed, **XGB_PARAMS).fit(Xs, ys)
    pred = model.predict(Xte)
    minority = int(np.bincount(y).argmin())
    res = dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred, pos_label=minority),
               base=max(np.bincount(yte)) / len(yte), n_test=len(yte), feats=feats)
    if want_shap:
        sv = shap.TreeExplainer(model).shap_values(Xte)
        res["shap"] = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    return res


rows, shap_rows = [], []
for a, b in itertools.combinations(ORDER, 2):
    main = run_pair(a, b, MAIN_SEED, want_shap=True)
    accs = [run_pair(a, b, s)["acc"] for s in SEEDS]
    top = main["shap"].index[:3].tolist()
    rows.append(dict(pair=f"{a} vs {b}", n=f"{(df.sport == a).sum()}/{(df.sport == b).sum()}",
                     n_features=len(main["feats"]),
                     dropped=", ".join(f for f in FEATS if f not in main["feats"]) or "-",
                     n_test=main["n_test"], acc_seed42=round(100 * main["acc"], 2),
                     f1_seed42=round(main["f1"], 2), majority_baseline=round(100 * main["base"], 2),
                     acc_mean_30seeds=round(100 * np.mean(accs), 2),
                     acc_sd_30seeds=round(100 * np.std(accs, ddof=1), 2), top1=top[0], top2=top[1], top3=top[2]))
    for f, v in main["shap"].items():
        shap_rows.append(dict(pair=f"{a} vs {b}", feature=f, mean_abs_shap=round(float(v), 4)))

res = pd.DataFrame(rows)
res.to_csv(out / "pairwise_results.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(shap_rows).to_csv(out / "pairwise_shap.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(res.drop(columns=["dropped"]).to_string(index=False))
print("\n", res[["pair", "dropped"]].to_string(index=False))
print("\nTop-1 SHAP feature counts:\n", res.top1.value_counts().to_string())
