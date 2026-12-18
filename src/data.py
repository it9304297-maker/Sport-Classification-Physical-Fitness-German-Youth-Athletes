"""Shared loading and feature definitions for the Lesinski et al. (2020) data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Lesinski2020_S1_Data.xlsx"

SPORT_NAMES = {1: "soccer", 2: "volleyball", 3: "rowing", 4: "handball", 5: "judo", 6: "canoe",
               7: "modern_pentathlon", 8: "ski_jumping", 9: "nordic_combined", 11: "basketball",
               12: "boxing", 13: "speed_skating", 14: "weightlifting", 15: "track_and_field",
               16: "swimming", 17: "gymnastics", 18: "badminton", 19: "wrestling"}

# Column positions in sheet "Tabelle1" of the original S1 Data file
RAW_COLUMNS = {0: "sport_code", 1: "sex_code", 2: "hand_dominance", 3: "foot_dominance", 4: "age",
               5: "age_rounded", 6: "maturity_offset", 7: "phv_stage", 8: "height_cm", 9: "height_m",
               10: "sitting_height", 11: "body_mass", 12: "BMI", 13: "T_test", 14: "grip_R", 15: "grip_L",
               16: "grip_dominant", 17: "Bourban", 18: "CMJ", 19: "DJ", 20: "DJ_PI", 21: "YBT_R_ant",
               22: "YBT_R_pm", 23: "YBT_R_pl", 24: "YBT_R_total", 25: "YBT_L_ant", 26: "YBT_L_pm",
               27: "YBT_L_pl", 28: "YBT_L_total", 29: "YBT_dominant_total"}

# The 13 features used in the study (Lee et al. 2024 also used 13: 3 body composition + 10 fitness)
FEATURES_13 = ["height_cm", "sitting_height", "body_mass", "BMI", "CMJ", "DJ", "DJ_PI", "T_test",
               "grip_mean", "Bourban", "YBT_ant_mean", "YBT_pm_mean", "YBT_pl_mean"]


def load_raw(path=RAW_PATH):
    """Original file with English column names; the single blank row is dropped (703 athletes)."""
    df = pd.read_excel(path, sheet_name="Tabelle1")
    df.columns = [RAW_COLUMNS[i] for i in range(len(df.columns))]
    df = df[df.sport_code.notna()].reset_index(drop=True)
    df["sport_code"] = df.sport_code.astype(int)
    df["sport"] = df.sport_code.map(SPORT_NAMES)
    df["sex"] = df.sex_code.map({1: "F", 2: "M"})
    return df


def _side_mean(df, right, left):
    # mean of right and left; if only one side was measured, that side is used
    return df[[right, left]].mean(axis=1, skipna=True)


def load_13(path=RAW_PATH):
    """703 athletes with sport, sex, age, PHV stage and the 13 study features."""
    df = load_raw(path)
    df["grip_mean"] = _side_mean(df, "grip_R", "grip_L")
    df["YBT_ant_mean"] = _side_mean(df, "YBT_R_ant", "YBT_L_ant")
    df["YBT_pm_mean"] = _side_mean(df, "YBT_R_pm", "YBT_L_pm")
    df["YBT_pl_mean"] = _side_mean(df, "YBT_R_pl", "YBT_L_pl")
    return df[["sport_code", "sport", "sex", "age", "phv_stage"] + FEATURES_13]
