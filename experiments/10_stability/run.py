"""Experiment 10: stability of the experiment 08 results.

The test sets of experiment 08 hold only 23-41 athletes, so one misclassified athlete moves
accuracy by 2.4-4.3 points. Three checks, all with the 5 sports, 12 items and the
hyper-parameters selected in experiment 08 (fixed, no new tuning):

  A. repeated stratified cross-validation: 10 repeats x 5 folds on all athletes of a pair,
     six models, mean and SD of accuracy
  B. 30 random seeds (1-30): new 80/20 split per seed, six models, test accuracy;
     SHAP top-3 of XGBoost per seed -> how often each item is in the top 3
  C. permutation test: sport labels shuffled 1,000 times, stratified 5-fold CV accuracy of
     LR (best mean accuracy in experiment 08) and XGBoost (the SHAP model); p-value

Imputation, scaling and SMOTE are fitted inside every training fold only.
Note: the fixed hyper-parameters were chosen on the experiment 08 training set (seed 42),
which overlaps with the data used here, so A and B can be slightly optimistic.

Usage (from the repository root): python experiments/10_stability/run.py
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, cross_val_score,
                                     permutation_test_score, train_test_split)

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_13  # noqa: E402
from src.lee_models import FEATURES_12, MODEL_NAMES, SPORTS, load_params, make_pipe  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
SEED = 42
SEEDS = range(1, 31)
N_PERM = 1000
P = load_params()
df = load_13()
df = df[df.sport.isin(SPORTS)].copy()
PAIRS = list(itertools.combinations(SPORTS, 2))


def pair_data(a, b):
    d = df[df.sport.isin([a, b])]
    return d[FEATURES_12], (d.sport == b).astype(int).values


t0 = time.time()
# A. repeated stratified CV ---------------------------------------------------------------
rows = []
for a, b in PAIRS:
    pair = f"{a} vs {b}"
    X, y = pair_data(a, b)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    for m in MODEL_NAMES:
        s = cross_val_score(make_pipe(m, P[(pair, m)], SEED), X, y, cv=rcv, scoring="accuracy", n_jobs=2)
        rows.append(dict(pair=pair, model=m, mean=round(100 * s.mean(), 2), sd=round(100 * s.std(), 2)))
    print(f"A {pair} {time.time() - t0:.0f}s", flush=True)
A = pd.DataFrame(rows)
A.to_csv(out / "A_repeated_cv.csv", index=False, encoding="utf-8-sig")

# B. 30 seeds -----------------------------------------------------------------------------
rows, shap_rows = [], []
for a, b in PAIRS:
    pair = f"{a} vs {b}"
    X, y = pair_data(a, b)
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        for m in MODEL_NAMES:
            pipe = make_pipe(m, P[(pair, m)], seed).fit(Xtr, ytr)
            rows.append(dict(pair=pair, seed=seed, model=m,
                             accuracy=round(100 * accuracy_score(yte, pipe.predict(Xte)), 2)))
            if m == "XGBoost":
                Xt = pipe.named_steps["scale"].transform(pipe.named_steps["impute"].transform(Xte))
                sv = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(Xt)
                top = pd.Series(np.abs(sv).mean(0), index=FEATURES_12).sort_values(ascending=False)
                for r, f in enumerate(top.index[:3], 1):
                    shap_rows.append(dict(pair=pair, seed=seed, rank=r, feature=f))
    print(f"B {pair} {time.time() - t0:.0f}s", flush=True)
B = pd.DataFrame(rows)
B.to_csv(out / "B_30_seeds_accuracy.csv", index=False, encoding="utf-8-sig")
BS = pd.DataFrame(shap_rows)
BS.to_csv(out / "B_30_seeds_shap_top3.csv", index=False, encoding="utf-8-sig")

# C. permutation test ---------------------------------------------------------------------
rows = []
for a, b in PAIRS:
    pair = f"{a} vs {b}"
    X, y = pair_data(a, b)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for m in ["LR", "XGBoost"]:
        score, perm, p = permutation_test_score(make_pipe(m, P[(pair, m)], SEED), X, y, cv=cv,
                                                n_permutations=N_PERM, random_state=SEED,
                                                scoring="accuracy", n_jobs=2)
        rows.append(dict(pair=pair, model=m, cv_accuracy=round(100 * score, 2),
                         permuted_mean=round(100 * perm.mean(), 2),
                         permuted_max=round(100 * perm.max(), 2), p_value=round(p, 4)))
    print(f"C {pair} {time.time() - t0:.0f}s", flush=True)
C = pd.DataFrame(rows)
C.to_csv(out / "C_permutation_test.csv", index=False, encoding="utf-8-sig")

# summaries -------------------------------------------------------------------------------
pd.set_option("display.width", 250)
exp08 = pd.read_csv(HERE.parents[1] / "experiments/08_lee_six_models_12_items/outputs/metrics_all_models.csv")
s08 = exp08.groupby("model").accuracy.mean()
sA = A.groupby("model")["mean"].mean()
sB = B.groupby("model").accuracy.agg(["mean", "std", "min", "max"])
summ = pd.DataFrame({"exp08_seed42": s08, "A_repeated_cv_mean": sA, "B_30seeds_mean": sB["mean"],
                     "B_30seeds_sd": sB["std"], "B_min": sB["min"], "B_max": sB["max"]}).loc[MODEL_NAMES].round(2)
summ.to_csv(out / "summary_by_model.csv", encoding="utf-8-sig")
print("\nMean accuracy over 10 pairs (%)\n", summ.to_string())

accA = A.pivot(index="pair", columns="model", values="mean")[MODEL_NAMES]
accA.to_csv(out / "A_repeated_cv_table.csv", encoding="utf-8-sig")
print("\nA. repeated 10x5 CV accuracy (%)\n", accA.to_string())
sdB = B.groupby(["pair", "model"]).accuracy.agg(["mean", "std"]).round(2).unstack()
sdB.to_csv(out / "B_30_seeds_table.csv", encoding="utf-8-sig")
print("\nB. 30 seeds mean (SD) per pair\n", sdB.to_string())

freq = (BS.groupby(["pair", "feature"]).size().rename("n_seeds_in_top3").reset_index()
        .sort_values(["pair", "n_seeds_in_top3"], ascending=[True, False]))
freq.to_csv(out / "B_shap_top3_frequency.csv", index=False, encoding="utf-8-sig")
s08shap = pd.read_csv(HERE.parents[1] / "experiments/08_lee_six_models_12_items/outputs/shap_top3_by_pair.csv")
stab = []
for _, r in s08shap.iterrows():
    f = freq[freq.pair == r.pair].set_index("feature").n_seeds_in_top3
    items = [x.strip() for x in r.top3_shap.split(",")]
    stab.append(dict(pair=r.pair, exp08_top3=r.top3_shap,
                     seeds_in_top3=" / ".join(str(int(f.get(i, 0))) for i in items),
                     most_frequent_3=", ".join(f.index[:3])))
stab = pd.DataFrame(stab)
stab.to_csv(out / "B_shap_top3_stability.csv", index=False, encoding="utf-8-sig")
print("\nB. experiment 08 SHAP top 3: in how many of 30 seeds is each item in the top 3\n",
      stab.to_string(index=False))
allf = BS.feature.value_counts()
print("\nB. items in a top 3, summed over 10 pairs x 30 seeds (max 300)\n", allf.to_string())
print("\nC. permutation test (1,000 permutations)\n", C.to_string(index=False))
print(f"\ntotal time {time.time() - t0:.0f}s")
