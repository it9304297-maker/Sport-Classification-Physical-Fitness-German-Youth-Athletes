"""Experiment 09: XGBoost feature importance, the second key-item method of Lee et al. (2024).

Lee et al. (2024) used two methods to find the key items of every pair: XGBoost feature
importance and SHAP. Experiment 08 only reported SHAP. This experiment refits the tuned XGBoost
of experiment 08 (same 5 sports, same 12 items, same split, same random search and seed 42,
so the selected model is identical) and reports:
  1. XGBoost built-in feature importance (importance_type="gain", the xgboost default)
  2. SHAP mean |value| on the test set (re-computed, must match experiment 08)
  3. top-3 items of both methods per pair and how many of them agree

Usage (from the repository root): python experiments/09_xgboost_feature_importance/run.py
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.data import FEATURES_13, load_13  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
SPORTS = ["handball", "judo", "canoe", "swimming", "volleyball"]  # experiment 04
SEED = 42
N_ITER = 30
FEATURES_12 = [f for f in FEATURES_13 if f != "grip_mean"]
GRID = {"model__n_estimators": randint(50, 500), "model__max_depth": randint(2, 9),
        "model__learning_rate": loguniform(1e-2, 3e-1), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4)}

df = load_13()
df = df[df.sport.isin(SPORTS)].copy()


def make_pipe():
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", MinMaxScaler(feature_range=(-1, 1))),
                     ("smote", SMOTE(random_state=SEED)),
                     ("model", XGBClassifier(eval_metric="logloss", random_state=SEED))])


rows, summary = [], []
t0 = time.time()
for a, b in itertools.combinations(SPORTS, 2):
    pair = f"{a} vs {b}"
    d = df[df.sport.isin([a, b])]
    X, y = d[FEATURES_12], (d.sport == b).astype(int).values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(make_pipe(), GRID, n_iter=N_ITER, cv=cv, scoring="accuracy",
                                random_state=SEED, n_jobs=2, error_score="raise")
    search.fit(Xtr, ytr)
    pipe = search.best_estimator_
    model = pipe.named_steps["model"]
    gain = pd.Series(model.feature_importances_, index=FEATURES_12)
    Xte_t = pipe.named_steps["scale"].transform(pipe.named_steps["impute"].transform(Xte))
    sv = shap.TreeExplainer(model).shap_values(Xte_t)
    shp = pd.Series(np.abs(sv).mean(0), index=FEATURES_12)
    g_rank = gain.rank(ascending=False, method="first").astype(int)
    s_rank = shp.rank(ascending=False, method="first").astype(int)
    for f in FEATURES_12:
        rows.append(dict(pair=pair, feature=f, importance_gain=round(float(gain[f]), 4),
                         rank_importance=int(g_rank[f]), mean_abs_shap=round(float(shp[f]), 4),
                         rank_shap=int(s_rank[f])))
    top_g = list(gain.sort_values(ascending=False).index[:3])
    top_s = list(shp.sort_values(ascending=False).index[:3])
    summary.append(dict(pair=pair, top3_importance=", ".join(top_g), top3_shap=", ".join(top_s),
                        n_same_in_top3=len(set(top_g) & set(top_s)),
                        same_top1=top_g[0] == top_s[0]))
    print(f"done {pair} {time.time() - t0:.0f}s", flush=True)

all_df = pd.DataFrame(rows)
all_df.to_csv(out / "importance_and_shap_all_items.csv", index=False, encoding="utf-8-sig")
summ = pd.DataFrame(summary)
summ.to_csv(out / "top3_importance_vs_shap.csv", index=False, encoding="utf-8-sig")

# check: SHAP must equal experiment 08
exp08 = pd.read_csv(ROOT / "experiments/08_lee_six_models_12_items/outputs/shap_xgboost_all_items.csv")
m = all_df.merge(exp08, on=["pair", "feature"], suffixes=("", "_exp08"))
diff = (m.mean_abs_shap - m.mean_abs_shap_exp08).abs().max()
print(f"\nmax |SHAP difference| vs experiment 08: {diff:.4f}  ({'identical model' if diff < 1e-3 else 'CHECK'})")

pd.set_option("display.width", 250)
print("\nTop 3 per pair: XGBoost feature importance (gain) vs SHAP\n", summ.to_string(index=False))
print(f"\nmean overlap in top 3: {summ.n_same_in_top3.mean():.1f} of 3; same top 1 in "
      f"{int(summ.same_top1.sum())} of {len(summ)} pairs")
cnt = pd.DataFrame({
    "importance_top3": all_df[all_df.rank_importance <= 3].feature.value_counts(),
    "shap_top3": all_df[all_df.rank_shap <= 3].feature.value_counts()}).fillna(0).astype(int)
cnt = cnt.sort_values(["importance_top3", "shap_top3"], ascending=False)
cnt.to_csv(out / "top3_counts.csv", encoding="utf-8-sig")
print("\nitems in a top 3 (count over 10 pairs)\n", cnt.to_string())
print(f"\ntotal time {time.time() - t0:.0f}s")
