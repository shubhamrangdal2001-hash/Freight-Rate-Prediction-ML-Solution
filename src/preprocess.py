"""
preprocess.py
─────────────
Data loading, cleaning, and feature engineering pipeline.

Target column : posted_rate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────
TARGET = "posted_rate"
CAT_COLS = ["equipment"]
DATE_COL = "date"
WEIGHT_COL = "weight"
MARKET_INDEX_COL = "market_index"
QUOTE_SIGNAL_COL = "quote_signal"

NUMERIC_COLS = [
    "distance",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in miles."""
    R = 3958.8  # Earth radius in miles
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


# ──────────────────────────────────────────────────────────────────────────────
# LOAD
# ──────────────────────────────────────────────────────────────────────────────

def load_raw(path: str | Path) -> pd.DataFrame:
    """Load raw CSV, parse dates."""
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLEAN
# ──────────────────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Data quality fixes:
      1. Remove rows where weight <= 0 (physically impossible for a load).
      2. Clamp market_index and quote_signal outliers using IQR (training only).
      3. Forward-fill missing market_index / quote_signal per date.
    """
    df = df.copy()

    # 1. Fix negative / zero weights (data-quality issue observed in EDA)
    bad_weight_mask = df[WEIGHT_COL] <= 0
    if bad_weight_mask.sum() > 0:
        print(f"  [clean] Removing {bad_weight_mask.sum()} rows with weight <= 0")
        df = df[~bad_weight_mask].copy()

    # 2. Fill missing market_index (a few NaN rows found in data)
    if df[MARKET_INDEX_COL].isna().sum() > 0:
        df[MARKET_INDEX_COL] = df[MARKET_INDEX_COL].interpolate(method="linear").ffill().bfill()

    # 3. Fill missing quote_signal
    if df[QUOTE_SIGNAL_COL].isna().sum() > 0:
        df[QUOTE_SIGNAL_COL] = df[QUOTE_SIGNAL_COL].interpolate(method="linear").ffill().bfill()

    return df


# ──────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features on top of the raw columns.

    New features:
      - day_of_week, day_of_year, month, week_of_year, quarter
      - is_weekend
      - haversine_dist  (straight-line distance from lat/lon)
      - rate_per_mile proxy (distance / weight)
      - equipment_* one-hot dummies
      - lat_lon_distance_ratio  (reported distance / haversine)
    """
    df = df.copy()

    # ── Date features ──────────────────────────────────────────────────────────
    df["day_of_week"] = df[DATE_COL].dt.dayofweek          # 0=Mon … 6=Sun
    df["day_of_year"] = df[DATE_COL].dt.dayofyear
    df["month"] = df[DATE_COL].dt.month
    df["week_of_year"] = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["quarter"] = df[DATE_COL].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["year"] = df[DATE_COL].dt.year

    # ── Geo features ───────────────────────────────────────────────────────────
    df["haversine_dist"] = haversine_distance(
        df["pickup_lat"], df["pickup_lon"],
        df["delivery_lat"], df["delivery_lon"],
    )
    # Ratio of reported distance to straight-line (detour factor)
    df["detour_factor"] = df["distance"] / (df["haversine_dist"] + 1e-6)
    df["detour_factor"] = df["detour_factor"].clip(0.9, 3.0)  # sanity clamp

    # ── Rate proxy ─────────────────────────────────────────────────────────────
    df["dist_per_weight"] = df["distance"] / (df[WEIGHT_COL] + 1e-6)
    df["dist_sq"] = df["distance"] ** 2

    # ── Equipment one-hot ──────────────────────────────────────────────────────
    df = pd.get_dummies(df, columns=CAT_COLS, drop_first=False, dtype=float)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# SPLIT HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def time_based_split(df: pd.DataFrame, val_frac: float = 0.20):
    """
    Temporal train/validation split.

    Loads are sorted by date. The most recent `val_frac` share of DATES
    form the validation set so that we always predict future loads with
    a model trained on past loads (mimicking real deployment).

    Returns
    -------
    train_df, val_df
    """
    all_dates = df[DATE_COL].sort_values().unique()
    cutoff_idx = int(len(all_dates) * (1 - val_frac))
    cutoff_date = all_dates[cutoff_idx]

    train_df = df[df[DATE_COL] < cutoff_date].copy()
    val_df = df[df[DATE_COL] >= cutoff_date].copy()

    print(
        f"  [split] Cutoff date : {cutoff_date.date()}\n"
        f"  [split] Train rows  : {len(train_df):,}  "
        f"({train_df[DATE_COL].min().date()} -> {train_df[DATE_COL].max().date()})\n"
        f"  [split] Val rows    : {len(val_df):,}  "
        f"({val_df[DATE_COL].min().date()} -> {val_df[DATE_COL].max().date()})"
    )
    return train_df, val_df


# ──────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return list of model input columns (excludes IDs, dates, target)."""
    drop = {"load_id", "pickup", "delivery", DATE_COL, TARGET}
    return [c for c in df.columns if c not in drop]


def prepare_train(path: str | Path, val_frac: float = 0.20):
    """
    End-to-end pipeline for training data.

    Returns
    -------
    X_train, y_train, X_val, y_val, feature_cols
    """
    print("[prepare_train] Loading …")
    df = load_raw(path)
    print(f"  Loaded {len(df):,} rows, {df.shape[1]} columns")

    print("[prepare_train] Cleaning …")
    df = clean(df, is_train=True)

    print("[prepare_train] Engineering features …")
    df = engineer_features(df)

    print("[prepare_train] Splitting …")
    train_df, val_df = time_based_split(df, val_frac=val_frac)

    feature_cols = get_feature_cols(train_df)

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET].values
    X_val = val_df[feature_cols].values
    y_val = val_df[TARGET].values

    return X_train, y_train, X_val, y_val, feature_cols


def prepare_inference(path: str | Path, feature_cols: list[str]) -> tuple[np.ndarray, pd.Series]:
    """
    End-to-end pipeline for inference data.

    Returns
    -------
    X, load_ids  (both have the same length after cleaning)
    """
    print("[prepare_inference] Loading …")
    df = load_raw(path)

    print("[prepare_inference] Cleaning …")
    df = clean(df, is_train=False)

    # Extract load_ids AFTER cleaning so lengths match the feature matrix
    load_ids = df["load_id"].reset_index(drop=True)

    print("[prepare_inference] Engineering features …")
    df = engineer_features(df)

    # Align columns (add any missing dummies with 0)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df = df[feature_cols]

    return df.values, load_ids


def prepare_december_inference(path: str | Path, feature_cols: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Inference pipeline for december-chart-inputs.csv.

    This file has no lat/lon, market_index, quote_signal, or load_id columns.
    We never drop rows — every date must be represented. Missing model features
    are filled with 0.0.

    Returns
    -------
    X, original_df
    """
    print("[prepare_december_inference] Loading …")
    df = pd.read_csv(path, parse_dates=[DATE_COL])
    original_df = df.copy()

    # ── Date features (same as engineer_features) ──────────────────────────────
    df["day_of_week"] = df[DATE_COL].dt.dayofweek
    df["day_of_year"] = df[DATE_COL].dt.dayofyear
    df["month"] = df[DATE_COL].dt.month
    df["week_of_year"] = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["quarter"] = df[DATE_COL].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["year"] = df[DATE_COL].dt.year

    # Equipment one-hot (december file has equipment column)
    if "equipment" in df.columns:
        df = pd.get_dummies(df, columns=["equipment"], drop_first=False, dtype=float)

    # Align to model feature set — fill any missing with 0
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df = df[feature_cols]

    return df.values, original_df
