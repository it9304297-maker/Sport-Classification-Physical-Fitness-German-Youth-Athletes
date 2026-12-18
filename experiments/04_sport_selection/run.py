"""Experiment 04: choose the sports for the Lee-style pairwise comparison.

Lee et al. (2024) compared 5 sports (10 pairs). Here a sport is kept when
  (1) it has >= MIN_N athletes, and
  (2) at least MIN_FEATURES of the 13 study features are measured in >= MIN_COVER of its athletes.

Usage (from the repository root): python experiments/04_sport_selection/run.py
"""
import itertools
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import FEATURES_13, load_13  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)
MIN_N = 40
MIN_COVER = 0.5
MIN_FEATURES = 12

df = load_13()
cover = df.groupby("sport")[FEATURES_13].apply(lambda g: g.notna().mean())
table = pd.DataFrame({
    "n": df.groupby("sport").size(),
    "F": df[df.sex == "F"].groupby("sport").size(),
    "M": df[df.sex == "M"].groupby("sport").size(),
    "features_with_cover": (cover >= MIN_COVER).sum(axis=1),
    "complete_cases_13": df.groupby("sport")[FEATURES_13].apply(lambda g: int(g.notna().all(axis=1).sum())),
    "missing_features": cover.apply(lambda r: ", ".join(f for f in FEATURES_13 if r[f] < MIN_COVER) or "-",
                                    axis=1),
}).fillna(0)
table[["n", "F", "M"]] = table[["n", "F", "M"]].astype(int)
table["selected"] = (table.n >= MIN_N) & (table.features_with_cover >= MIN_FEATURES)
table = table.sort_values(["selected", "n"], ascending=False)
table.to_csv(out / "sport_selection.csv", encoding="utf-8-sig")
(cover * 100).round(1).to_csv(out / "feature_coverage_percent.csv", encoding="utf-8-sig")

pd.set_option("display.width", 250)
print(f"rule: n >= {MIN_N} and >= {MIN_FEATURES} of 13 features measured in >= {int(MIN_COVER * 100)}% of athletes\n")
print(table.to_string())

selected = table[table.selected].index.tolist()
pairs = list(itertools.combinations(selected, 2))
print(f"\nselected sports ({len(selected)}): {', '.join(selected)}")
print(f"pairs ({len(pairs)}):")
for a, b in pairs:
    shared = [f for f in FEATURES_13 if cover.loc[a, f] >= MIN_COVER and cover.loc[b, f] >= MIN_COVER]
    print(f"  {a} vs {b}: {len(shared)} features")
pd.DataFrame(pairs, columns=["sport_a", "sport_b"]).to_csv(out / "selected_pairs.csv", index=False)
