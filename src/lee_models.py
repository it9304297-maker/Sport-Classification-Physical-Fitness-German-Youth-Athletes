"""Shared pieces for experiments 10-12: the Lee et al. (2024) pipeline with the
hyper-parameters selected in experiment 08 (fixed, no new tuning)."""
import ast
import re
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data import FEATURES_13

ROOT = Path(__file__).resolve().parents[1]
SPORTS = ["handball", "judo", "canoe", "swimming", "volleyball"]   # experiment 04
FEATURES_12 = [f for f in FEATURES_13 if f != "grip_mean"]         # experiment 08
MODEL_NAMES = ["LR", "SVM", "ElasticNet", "ANN", "RF", "XGBoost"]
PARAMS_CSV = ROOT / "experiments/08_lee_six_models_12_items/outputs/best_hyperparameters.csv"


def _base(name):
    return {"LR": LogisticRegression(max_iter=5000),
            "SVM": SVC(kernel="rbf", probability=True),
            "ElasticNet": LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000),
            "ANN": MLPClassifier(max_iter=1000),
            "RF": RandomForestClassifier(),
            "XGBoost": XGBClassifier(eval_metric="logloss", n_jobs=1)}[name]


def load_params():
    """{(pair, model): params} as selected by random search in experiment 08."""
    tab = pd.read_csv(PARAMS_CSV)
    out = {}
    for _, r in tab.iterrows():
        txt = re.sub(r"np\.float64\(([^)]*)\)", r"\1", r.params)
        out[(r.pair, r.model)] = ast.literal_eval(txt)
    return out


def make_pipe(name, params, seed, pre=None):
    """impute (median) -> [optional adjustment] -> scale [-1, 1] -> SMOTE -> model."""
    model = _base(name).set_params(**params, random_state=seed)
    steps = [("impute", SimpleImputer(strategy="median"))]
    if pre is not None:
        steps.append(("adjust", pre))
    steps += [("scale", MinMaxScaler(feature_range=(-1, 1))),
              ("smote", SMOTE(random_state=seed)),
              ("model", model)]
    return Pipeline(steps)


def repeated_cv(X, y, pair, params, seed=42, n_repeats=10, models=MODEL_NAMES, pre=None, features=None):
    """10 x 5 repeated stratified CV with fixed parameters.

    Returns (accuracy rows, mean |SHAP| of XGBoost over all out-of-fold athletes).
    Each athlete appears once per repeat, so the SHAP mean covers 10 x n athletes.
    """
    import numpy as np
    import shap
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import RepeatedStratifiedKFold

    features = features or FEATURES_12
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    acc = {m: [] for m in models}
    shap_sum, shap_n = np.zeros(len(features)), 0
    for tr, te in rcv.split(X, y):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        for m in models:
            pipe = make_pipe(m, params[(pair, m)], seed, pre=None if pre is None else clone(pre)).fit(Xtr, ytr)
            acc[m].append(accuracy_score(yte, pipe.predict(Xte)))
            if m == "XGBoost":
                Xt = pipe[:-2].transform(Xte)
                sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
                shap_sum += np.abs(sv).sum(0)
                shap_n += len(te)
    rows = [dict(pair=pair, model=m, mean=round(100 * np.mean(v), 2), sd=round(100 * np.std(v), 2))
            for m, v in acc.items()]
    return rows, pd.Series(shap_sum / max(shap_n, 1), index=features)
