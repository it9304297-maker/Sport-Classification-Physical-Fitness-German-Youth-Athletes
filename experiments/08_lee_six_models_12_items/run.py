"""Experiment 08: same pipeline as experiment 07, but every pair uses the same 12 items
(grip strength removed, because volleyball has no grip data), as Lee et al. (2024) used one
feature set for all pairs.

For every pair:
  1. the same 12 items for all pairs (13 study items minus grip_mean)
  2. 80/20 split, stratified by sport (seed 42)
  3. inside every fit: median imputation -> scaling to [-1, 1] -> SMOTE (1:1) -> model,
     so imputation, scaling and oversampling only ever see training folds
  4. six models (LR, SVM, Elastic Net, ANN, RF, XGBoost), hyper-parameters by random search
     with stratified 5-fold CV on the training set, selected by mean accuracy
  5. test-set accuracy, precision, recall, F1, ROC-AUC
  6. SHAP on the tuned XGBoost: top-3 items per pair
  7. F1 heat map of sport similarity

Usage (from the repository root): python experiments/08_lee_six_models_12_items/run.py
"""
import itertools
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import Pipeline  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,  # noqa: E402
                             roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import FEATURES_13, load_13  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
SPORTS = ["handball", "judo", "canoe", "swimming", "volleyball"]  # experiment 04
SEED = 42
N_ITER = 30          # random-search candidates per model
FEATURES_12 = [f for f in FEATURES_13 if f != "grip_mean"]

MODELS = {
    "LR": (LogisticRegression(max_iter=5000),
           {"model__C": loguniform(1e-3, 1e2)}),
    "SVM": (SVC(kernel="rbf", probability=True),
            {"model__C": loguniform(1e-2, 1e3), "model__gamma": loguniform(1e-4, 1e1)}),
    "ElasticNet": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000),
                   {"model__C": loguniform(1e-3, 1e2), "model__l1_ratio": uniform(0, 1)}),
    "ANN": (MLPClassifier(max_iter=1000, early_stopping=False),
            {"model__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32)],
             "model__alpha": loguniform(1e-5, 1e-1), "model__learning_rate_init": loguniform(1e-4, 1e-2)}),
    "RF": (RandomForestClassifier(),
           {"model__n_estimators": randint(100, 600), "model__max_depth": [None, 3, 5, 8, 12],
            "model__min_samples_leaf": randint(1, 6), "model__max_features": ["sqrt", "log2", None]}),
    "XGBoost": (XGBClassifier(eval_metric="logloss"),
                {"model__n_estimators": randint(50, 500), "model__max_depth": randint(2, 9),
                 "model__learning_rate": loguniform(1e-2, 3e-1), "model__subsample": uniform(0.6, 0.4),
                 "model__colsample_bytree": uniform(0.6, 0.4)}),
}

df = load_13()
df = df[df.sport.isin(SPORTS)].copy()


def make_pipe(model):
    model = model.set_params(random_state=SEED)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", MinMaxScaler(feature_range=(-1, 1))),
                     ("smote", SMOTE(random_state=SEED)),
                     ("model", model)])


metric_rows, shap_rows, best_params = [], [], []
t0 = time.time()
for a, b in itertools.combinations(SPORTS, 2):
    d = df[df.sport.isin([a, b])]
    feats = FEATURES_12
    X, y = d[feats], (d.sport == b).astype(int).values      # positive class = second sport
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    base = max(np.bincount(yte)) / len(yte)
    for name, (model, grid) in MODELS.items():
        search = RandomizedSearchCV(make_pipe(model), grid, n_iter=N_ITER, cv=cv, scoring="accuracy",
                                    random_state=SEED, n_jobs=2, error_score="raise")
        search.fit(Xtr, ytr)
        pred = search.predict(Xte)
        prob = search.predict_proba(Xte)[:, 1]
        metric_rows.append(dict(pair=f"{a} vs {b}", model=name, n_train=len(ytr), n_test=len(yte),
                                n_features=len(feats), cv_accuracy=round(100 * search.best_score_, 2),
                                accuracy=round(100 * accuracy_score(yte, pred), 2),
                                precision=round(precision_score(yte, pred, zero_division=0), 3),
                                recall=round(recall_score(yte, pred), 3),
                                f1=round(f1_score(yte, pred), 3),
                                f1_macro=round(f1_score(yte, pred, average="macro"), 3),
                                roc_auc=round(roc_auc_score(yte, prob), 3),
                                majority_baseline=round(100 * base, 2)))
        best_params.append(dict(pair=f"{a} vs {b}", model=name,
                                params={k.replace("model__", ""): (round(v, 6) if isinstance(v, float) else v)
                                        for k, v in search.best_params_.items()}))
        if name == "XGBoost":
            pipe = search.best_estimator_
            Xte_t = pipe.named_steps["scale"].transform(pipe.named_steps["impute"].transform(Xte))
            sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xte_t)
            imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
            for rank, (f, v) in enumerate(imp.items(), 1):
                shap_rows.append(dict(pair=f"{a} vs {b}", rank=rank, feature=f, mean_abs_shap=round(float(v), 4)))
    print(f"done {a} vs {b} ({len(feats)} items) {time.time() - t0:.0f}s", flush=True)

metrics = pd.DataFrame(metric_rows)
metrics.to_csv(out / "metrics_all_models.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(best_params).to_csv(out / "best_hyperparameters.csv", index=False, encoding="utf-8-sig")
shap_df = pd.DataFrame(shap_rows)
shap_df.to_csv(out / "shap_xgboost_all_items.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
acc = metrics.pivot(index="pair", columns="model", values="accuracy")[list(MODELS)]
acc.loc["mean"] = acc.mean().round(2)
acc.to_csv(out / "accuracy_table.csv", encoding="utf-8-sig")
print("\nTest accuracy (%)\n", acc.to_string())
f1t = metrics.pivot(index="pair", columns="model", values="f1_macro")[list(MODELS)]
f1t.loc["mean"] = f1t.mean().round(3)
print("\nTest macro F1\n", f1t.to_string())
print("\nMajority baseline (%)\n", metrics.drop_duplicates("pair").set_index("pair").majority_baseline.to_string())

top3 = (shap_df[shap_df["rank"] <= 3].groupby("pair").feature.apply(lambda s: ", ".join(s))
        .rename("top3_shap").reset_index())
top3.to_csv(out / "shap_top3_by_pair.csv", index=False, encoding="utf-8-sig")
print("\nXGBoost SHAP top 3\n", top3.to_string(index=False))
print("\nitems in a top-3 (count over 10 pairs)\n",
      shap_df[shap_df["rank"] <= 3].feature.value_counts().to_string())

# F1 heat map (XGBoost, macro F1): high = easy to tell apart, low = similar sports
xgb = metrics[metrics.model == "XGBoost"]
H = pd.DataFrame(np.nan, index=SPORTS, columns=SPORTS)
for _, r in xgb.iterrows():
    a, b = r.pair.split(" vs ")
    H.loc[a, b] = H.loc[b, a] = r.f1_macro
H.to_csv(out / "f1_heatmap_xgboost.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(H.values, cmap="Blues", vmin=0.5, vmax=1.0)
ax.set_xticks(range(5), SPORTS, rotation=30, ha="right")
ax.set_yticks(range(5), SPORTS)
for i in range(5):
    for j in range(5):
        if not np.isnan(H.values[i, j]):
            ax.text(j, i, f"{H.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if H.values[i, j] > 0.8 else "black")
fig.colorbar(im, ax=ax, label="macro F1 (XGBoost)")
ax.set_title("Pairwise separability of sports")
fig.tight_layout()
fig.savefig(out / "f1_heatmap_xgboost.png", dpi=200)
print(f"\ntotal time {time.time() - t0:.0f}s")
