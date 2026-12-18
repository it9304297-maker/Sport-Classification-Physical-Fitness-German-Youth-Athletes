"""Experiment 02: find the items and sport pairs with the largest differences.

Part A - for the six largest sports, Kruskal-Wallis epsilon-squared of each feature,
         raw and after removing age (linear, within each sex).
Part B - for every pair of sports with >= 20 athletes, the mean absolute difference of the
         standardised features (z-scores), raw and age/sex-adjusted.

Usage (from the repository root): python experiments/02_pair_screening/run.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import FEATURES_13, load_13  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
SIX = ["handball", "soccer", "judo", "swimming", "canoe", "volleyball"]
MIN_SPORT_N = 20
MIN_COVER = 0.5  # a feature is compared only if >= 50% of athletes in both sports have it

df = load_13()
df_age = df[df.age.notna()].copy()


def age_adjusted(d):
    """Residual of each feature after a linear fit on age, fitted separately for each sex."""
    r = d.copy()
    for f in FEATURES_13:
        r[f] = np.nan
        for sex in ("F", "M"):
            m = (d.sex == sex) & d[f].notna()
            coef = np.polyfit(d.loc[m, "age"], d.loc[m, f], 1)
            r.loc[m, f] = d.loc[m, f] - np.polyval(coef, d.loc[m, "age"])
    return r


def epsilon_sq(d, f):
    x = d[[f, "sport"]].dropna()
    groups = [g[f].values for _, g in x.groupby("sport")]
    h, p = stats.kruskal(*groups)
    k, n = len(groups), len(x)
    return (h - k + 1) / (n - k), p, n


# ---- Part A
six_raw = df[df.sport.isin(SIX)]
six_adj = age_adjusted(df_age)[lambda d: d.sport.isin(SIX)]
rows = []
for f in FEATURES_13:
    e_raw, p_raw, n = epsilon_sq(six_raw, f)
    e_adj, p_adj, _ = epsilon_sq(six_adj, f)
    rows.append(dict(feature=f, n=n, eps2_raw=round(e_raw, 3), p_raw=p_raw,
                     eps2_age_sex_adjusted=round(e_adj, 3), p_adjusted=p_adj))
part_a = pd.DataFrame(rows).sort_values("eps2_age_sex_adjusted", ascending=False)
part_a.to_csv(out / "A_feature_differences_six_sports.csv", index=False, encoding="utf-8-sig")
print("Part A - differences across the six largest sports\n", part_a.to_string(index=False))
print("\nmean age by sport:\n", six_raw.groupby("sport").age.agg(["mean", "std"]).round(1).to_string())


# ---- Part B
def zscore(d):
    z = d.copy()
    z[FEATURES_13] = (d[FEATURES_13] - d[FEATURES_13].mean()) / d[FEATURES_13].std()
    return z


z_raw, z_adj = zscore(df), zscore(age_adjusted(df_age))
sports = [s for s, n in df.sport.value_counts().items() if n >= MIN_SPORT_N]
rows = []
for a, b in itertools.combinations(sports, 2):
    rec = dict(pair=f"{a} vs {b}", n_a=int((df.sport == a).sum()), n_b=int((df.sport == b).sum()),
               age_gap=round(abs(df[df.sport == a].age.mean() - df[df.sport == b].age.mean()), 1))
    for label, z in (("raw", z_raw), ("adjusted", z_adj)):
        A, B = z[z.sport == a], z[z.sport == b]
        diffs = {f: abs(A[f].mean() - B[f].mean()) for f in FEATURES_13
                 if A[f].notna().mean() >= MIN_COVER and B[f].notna().mean() >= MIN_COVER}
        rec[f"mean_diff_{label}"] = round(float(np.mean(list(diffs.values()))), 2)
        rec[f"n_features_{label}"] = len(diffs)
        rec[f"top3_{label}"] = ", ".join(sorted(diffs, key=diffs.get, reverse=True)[:3])
    rows.append(rec)
part_b = pd.DataFrame(rows).sort_values("mean_diff_raw", ascending=False)
part_b.to_csv(out / "B_pair_ranking.csv", index=False, encoding="utf-8-sig")
cols = ["pair", "n_a", "n_b", "age_gap", "mean_diff_raw", "mean_diff_adjusted", "n_features_raw"]
print(f"\nPart B - {len(part_b)} pairs of the {len(sports)} sports with >= {MIN_SPORT_N} athletes, top 15 (raw)\n",
      part_b[cols].head(15).to_string(index=False))
print("\ntop 15 after age/sex adjustment\n",
      part_b.sort_values("mean_diff_adjusted", ascending=False)[cols].head(15).to_string(index=False))
