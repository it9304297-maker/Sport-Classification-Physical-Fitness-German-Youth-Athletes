"""Experiment 01: build the 13-feature data set and check data quality.

Usage (from the repository root): python experiments/01_data_cleaning/run.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.data import FEATURES_13, load_raw, load_13  # noqa: E402

out = HERE / "outputs"
out.mkdir(exist_ok=True)

raw_rows = 704  # rows in sheet "Tabelle1", one of them blank
raw = load_raw()
df = load_13()

print(f"athletes after dropping the blank row: {len(df)} (original sheet has {raw_rows} rows)")
print("sex counts:", df.sex.value_counts().to_dict(), "| paper text reports F 283 / M 420")
print("athletes without age:", int(df.age.isna().sum()), df.loc[df.age.isna(), ["sport", "sex"]].to_dict("records"))
print("duplicated rows in the original data:", int(raw.duplicated().sum()))

counts = df.groupby("sport")[FEATURES_13].count()
counts.insert(0, "M", df[df.sex == "M"].groupby("sport").size())
counts.insert(0, "F", df[df.sex == "F"].groupby("sport").size())
counts.insert(0, "n", df.groupby("sport").size())
counts = counts.fillna(0).astype(int).sort_values("n", ascending=False)
counts.to_csv(out / "valid_counts_by_sport.csv", encoding="utf-8-sig")
print("\nvalid measurements per sport and feature:\n", counts.to_string())

missing = (df[FEATURES_13].isna().mean() * 100).round(1).rename("missing_%")
missing.to_csv(out / "missing_rate.csv", encoding="utf-8-sig")
print("\nmissing rate (%):\n", missing.to_string())

df.to_csv(out / "features_13.csv", index=False, encoding="utf-8-sig")
print("\nsaved experiments/01_data_cleaning/outputs/features_13.csv")
