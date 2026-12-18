"""Experiment 05: which of the 13 items differ most among the five selected sports.

Part A - all five sports together: Kruskal-Wallis epsilon-squared per item,
         raw and after removing age (linear fit within each sex).
Part B - each of the 10 pairs: Cohen's d per item (raw and age/sex-adjusted), top 3 items.

Usage (from the repository root): python experiments/05_feature_differences/run.py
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
SPORTS = ["handball", "judo", "canoe", "swimming", "volleyball"]  # from experiment 04
MIN_COVER = 0.5

df = load_13()
df = df[df.sport.isin(SPORTS)].copy()


def age_adjusted(d):
    r = d[d.age.notna()].copy()
    for f in FEATURES_13:
        vals = pd.Series(np.nan, index=r.index)
        for sex in ("F", "M"):
            m = (r.sex == sex) & r[f].notna()
            coef = np.polyfit(r.loc[m, "age"], r.loc[m, f], 1)
            vals[m] = r.loc[m, f] - np.polyval(coef, r.loc[m, "age"])
        r[f] = vals
    return r


def epsilon_sq(d, f):
    x = d[[f, "sport"]].dropna()
    groups = [g[f].values for _, g in x.groupby("sport")]
    h, p = stats.kruskal(*groups)
    k, n = len(groups), len(x)
    return (h - k + 1) / (n - k), p, n, k


def cohens_d(a, b):
    a, b = a.dropna(), b.dropna()
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


adj = age_adjusted(df)

# ---- Part A
rows = []
for f in FEATURES_13:
    e_raw, p_raw, n, k = epsilon_sq(df, f)
    e_adj, p_adj, _, _ = epsilon_sq(adj, f)
    rows.append(dict(feature=f, n=n, sports_measured=k, eps2_raw=round(e_raw, 3), p_raw=p_raw,
                     eps2_adjusted=round(e_adj, 3), p_adjusted=p_adj))
part_a = pd.DataFrame(rows).sort_values("eps2_adjusted", ascending=False)
part_a.to_csv(out / "A_feature_differences_five_sports.csv", index=False, encoding="utf-8-sig")
print("Part A - five sports together (grip: volleyball not measured, 4 sports)\n", part_a.to_string(index=False))
print("\nmean age by sport\n", df.groupby("sport").age.agg(["mean", "std"]).round(1).to_string())
print("\nmedian by sport\n", df.groupby("sport")[FEATURES_13].median().round(1).T.to_string())

# ---- Part B
rows = []
for a, b in itertools.combinations(SPORTS, 2):
    rec = dict(pair=f"{a} vs {b}")
    for label, d in (("raw", df), ("adjusted", adj)):
        A, B = d[d.sport == a], d[d.sport == b]
        ds = {f: cohens_d(A[f], B[f]) for f in FEATURES_13
              if A[f].notna().mean() >= MIN_COVER and B[f].notna().mean() >= MIN_COVER}
        top = sorted(ds, key=lambda f: abs(ds[f]), reverse=True)[:3]
        rec[f"top3_{label}"] = ", ".join(f"{f} ({ds[f]:+.2f})" for f in top)
    rows.append(rec)
part_b = pd.DataFrame(rows)
part_b.to_csv(out / "B_top3_items_by_pair.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print("\nPart B - top 3 items per pair (Cohen's d; positive = first sport higher)\n", part_b.to_string(index=False))
