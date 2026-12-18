"""Experiment 06: item differences and pair ranking across all 18 sports (no sample-size cut-off).

Part A - all 18 sports together: Kruskal-Wallis epsilon-squared per item, raw and age/sex-adjusted.
Part B - all 153 pairs: mean |standardised difference| over shared items, raw and age/sex-adjusted,
         with the top 3 items (Cohen's d) per pair.

Usage (from the repository root): python experiments/06_all_18_sports/run.py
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
MIN_COVER = 0.5  # an item is compared only if >= 50% of athletes in both sports have it

df = load_13()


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
    groups = [g[f].values for _, g in x.groupby("sport") if len(g) >= 3]
    h, p = stats.kruskal(*groups)
    k, n = len(groups), sum(len(g) for g in groups)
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
part_a.to_csv(out / "A_feature_differences_18_sports.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 90)
print("Part A - all 18 sports (a sport enters an item's test if >= 3 athletes have that item)\n",
      part_a.to_string(index=False))

# ---- Part B
z = lambda d: d.assign(**{f: (d[f] - d[f].mean()) / d[f].std() for f in FEATURES_13})  # noqa: E731
z_raw, z_adj = z(df), z(adj)
sports = df.sport.value_counts().index.tolist()
rows = []
for a, b in itertools.combinations(sports, 2):
    rec = dict(pair=f"{a} vs {b}", n_a=int((df.sport == a).sum()), n_b=int((df.sport == b).sum()),
               age_gap=round(abs(df[df.sport == a].age.mean() - df[df.sport == b].age.mean()), 1))
    for label, zz, d in (("raw", z_raw, df), ("adjusted", z_adj, adj)):
        shared = [f for f in FEATURES_13 if d.loc[d.sport == a, f].notna().mean() >= MIN_COVER
                  and d.loc[d.sport == b, f].notna().mean() >= MIN_COVER]
        rec[f"n_items_{label}"] = len(shared)
        if not shared:
            rec[f"mean_diff_{label}"], rec[f"top3_{label}"] = np.nan, "-"
            continue
        A, B = zz[zz.sport == a], zz[zz.sport == b]
        rec[f"mean_diff_{label}"] = round(float(np.mean([abs(A[f].mean() - B[f].mean()) for f in shared])), 2)
        ds = {f: cohens_d(d.loc[d.sport == a, f], d.loc[d.sport == b, f]) for f in shared}
        top = sorted(ds, key=lambda f: abs(ds[f]), reverse=True)[:3]
        rec[f"top3_{label}"] = ", ".join(f"{f} ({ds[f]:+.2f})" for f in top)
    rows.append(rec)
part_b = pd.DataFrame(rows).sort_values("mean_diff_adjusted", ascending=False)
part_b.to_csv(out / "B_pair_ranking_153_pairs.csv", index=False, encoding="utf-8-sig")

cols = ["pair", "n_a", "n_b", "age_gap", "n_items_adjusted", "mean_diff_raw", "mean_diff_adjusted", "top3_adjusted"]
print(f"\nPart B - {len(part_b)} pairs, top 20 after age/sex adjustment\n", part_b[cols].head(20).to_string(index=False))
print("\nitems available per pair (adjusted):\n", part_b.n_items_adjusted.value_counts().sort_index().to_string())

top1 = part_b.top3_adjusted.str.split(" ").str[0]
print("\nmost frequent top-1 item across 153 pairs (adjusted):\n", top1.value_counts().head(8).to_string())
