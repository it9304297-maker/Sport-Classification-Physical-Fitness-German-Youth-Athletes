"""Experiment 11: female and male athletes analysed separately.

Lee et al. (2024) studied male athletes only. Here the same 5 sports, 10 pairs and 12 items
are analysed three times: all athletes, female only, male only. Because the single-sex groups
are small (21-84 per sport), results use 10 x 5 repeated stratified cross-validation instead
of one 80/20 split:
  - accuracy (mean, SD) of the six models with the experiment 08 hyper-parameters (fixed)
  - XGBoost SHAP: mean |SHAP| over all out-of-fold athletes -> top 3 items per pair
Imputation, scaling and SMOTE are fitted inside every training fold only.

Usage (from the repository root): python experiments/11_sex_separated/run.py
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import load_13  # noqa: E402
from src.lee_models import FEATURES_12, MODEL_NAMES, SPORTS, load_params, repeated_cv  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
P = load_params()
df = load_13()
df = df[df.sport.isin(SPORTS)].copy()
GROUPS = {"all": df, "female": df[df.sex == "F"], "male": df[df.sex == "M"]}

sizes = df.groupby(["sport", "sex"]).size().unstack()
sizes["all"] = sizes.sum(1)
sizes.to_csv(out / "group_sizes.csv", encoding="utf-8-sig")
print("athletes per sport and sex\n", sizes.to_string(), "\n")

acc_rows, shap_rows = [], []
t0 = time.time()
for g, d in GROUPS.items():
    for a, b in itertools.combinations(SPORTS, 2):
        pair = f"{a} vs {b}"
        dd = d[d.sport.isin([a, b])]
        X, y = dd[FEATURES_12], (dd.sport == b).astype(int).values
        rows, shp = repeated_cv(X, y, pair, P)
        for r in rows:
            acc_rows.append(dict(group=g, n=len(y), **r))
        for rank, (f, v) in enumerate(shp.sort_values(ascending=False).items(), 1):
            shap_rows.append(dict(group=g, pair=pair, rank=rank, feature=f, mean_abs_shap=round(float(v), 4)))
        print(f"{g:6s} {pair} n={len(y)} {time.time() - t0:.0f}s", flush=True)

acc = pd.DataFrame(acc_rows)
acc.to_csv(out / "accuracy_by_group.csv", index=False, encoding="utf-8-sig")
shp = pd.DataFrame(shap_rows)
shp.to_csv(out / "shap_by_group.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
mean_acc = acc.groupby(["model", "group"])["mean"].mean().unstack()[["all", "female", "male"]].loc[MODEL_NAMES].round(2)
mean_acc.to_csv(out / "mean_accuracy_by_model.csv", encoding="utf-8-sig")
print("\nMean accuracy over 10 pairs (%), 10x5 repeated CV\n", mean_acc.to_string())
best = acc[acc.model == "LR"].pivot(index="pair", columns="group", values="mean")[["all", "female", "male"]]
best.to_csv(out / "LR_accuracy_by_pair.csv", encoding="utf-8-sig")
print("\nLR accuracy per pair (%)\n", best.to_string())

top3 = (shp[shp["rank"] <= 3].groupby(["pair", "group"]).feature.apply(lambda s: ", ".join(s))
        .unstack()[["all", "female", "male"]])
cmp_rows = []
for pair, r in top3.iterrows():
    f, m = set(r.female.split(", ")), set(r.male.split(", "))
    cmp_rows.append(dict(pair=pair, all=r["all"], female=r.female, male=r.male, n_same_female_male=len(f & m)))
cmp = pd.DataFrame(cmp_rows)
cmp.to_csv(out / "shap_top3_by_group.csv", index=False, encoding="utf-8-sig")
print("\nXGBoost SHAP top 3\n", cmp.to_string(index=False))
print(f"\nmean overlap female vs male: {cmp.n_same_female_male.mean():.1f} of 3")
cnt = shp[shp["rank"] <= 3].groupby(["feature", "group"]).size().unstack(fill_value=0)[["all", "female", "male"]]
cnt = cnt.sort_values("all", ascending=False)
cnt.to_csv(out / "top3_counts_by_group.csv", encoding="utf-8-sig")
print("\nitems in a top 3 (count over 10 pairs)\n", cnt.to_string())
print(f"\ntotal time {time.time() - t0:.0f}s")
