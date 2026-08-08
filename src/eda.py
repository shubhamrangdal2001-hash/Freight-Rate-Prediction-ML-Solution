"""
eda.py
──────
Generate EDA charts for the freight-rate report.

Saves all figures to the charts/ directory in the project root.

Usage
-----
  python -m src.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from src.preprocess import load_raw, clean, engineer_features

# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = ROOT / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

TRAIN_PATH = ROOT / "train-test.csv"
MODEL_PATH = ROOT / "model.joblib"
FEAT_PATH  = ROOT / "feature_cols.joblib"

STYLE = {
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.color":         "#E5E9EF",
    "grid.linewidth":     0.8,
    "font.family":        "sans-serif",
    "figure.facecolor":   "white",
}
plt.rcParams.update(STYLE)

TEAL = "#064A56"
ACCENT = "#1AA3B5"
WARN   = "#E8863A"


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def save(fig: plt.Figure, name: str) -> Path:
    p = CHARTS_DIR / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [eda] Saved {p}")
    return p


# ──────────────────────────────────────────────────────────────────────────────
# 1. RATE DISTRIBUTION
# ──────────────────────────────────────────────────────────────────────────────

def plot_rate_distribution(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram
    axes[0].hist(df["posted_rate"], bins=80, color=TEAL, alpha=0.85, edgecolor="white")
    axes[0].set_title("Posted Rate Distribution", fontweight="bold")
    axes[0].set_xlabel("Rate ($)")
    axes[0].set_ylabel("Count")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Box-plot per equipment type
    equip_order = df.groupby("equipment")["posted_rate"].median().sort_values(ascending=False).index.tolist()
    data = [df.loc[df["equipment"] == eq, "posted_rate"].values for eq in equip_order]
    bp = axes[1].boxplot(data, patch_artist=True, notch=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(TEAL)
        patch.set_alpha(0.7)
    axes[1].set_xticklabels(equip_order, rotation=25, ha="right")
    axes[1].set_title("Rate by Equipment Type", fontweight="bold")
    axes[1].set_ylabel("Rate ($)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    fig.tight_layout()
    return save(fig, "rate_distribution.png")


# ──────────────────────────────────────────────────────────────────────────────
# 2. TEMPORAL TREND
# ──────────────────────────────────────────────────────────────────────────────

def plot_temporal_trend(df: pd.DataFrame) -> Path:
    monthly = (
        df.set_index("date")["posted_rate"]
        .resample("ME")
        .agg(["mean", "median"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly["date"], monthly["mean"],   color=TEAL,   linewidth=2,   label="Mean rate",   marker="o", markersize=3)
    ax.plot(monthly["date"], monthly["median"], color=ACCENT, linewidth=1.6, label="Median rate", linestyle="--")
    ax.set_title("Monthly Average Posted Rate (2023–2025)", fontweight="bold")
    ax.set_ylabel("Rate ($)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return save(fig, "temporal_trend.png")


# ──────────────────────────────────────────────────────────────────────────────
# 3. DATA-QUALITY: BAD WEIGHT ROWS
# ──────────────────────────────────────────────────────────────────────────────

def plot_data_quality(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Weight scatter — raw
    sample_raw = raw_df.sample(min(5000, len(raw_df)), random_state=42)
    bad  = sample_raw[sample_raw["weight"] <= 0]
    good = sample_raw[sample_raw["weight"] > 0]
    axes[0].scatter(good["weight"], good["posted_rate"] if "posted_rate" in good else [0]*len(good),
                    alpha=0.2, s=6, color=TEAL,  label=f"Valid ({len(good):,})")
    if len(bad) > 0:
        axes[0].scatter(bad["weight"].abs(), [0]*len(bad), alpha=0.7, s=12,
                        color=WARN, marker="x", label=f"Bad weight ({len(bad):,})")
    axes[0].set_xlabel("Weight (lbs)")
    axes[0].set_ylabel("Rate ($)")
    axes[0].set_title("Data Quality — Weight vs Rate (raw sample)", fontweight="bold")
    axes[0].legend(fontsize=8)

    # Missing values heatmap
    missing = raw_df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        missing = pd.Series({"(none)": 0})
    axes[1].barh(missing.index, missing.values, color=WARN, alpha=0.8)
    axes[1].set_title("Missing Values per Column (raw)", fontweight="bold")
    axes[1].set_xlabel("Number of missing rows")
    for i, v in enumerate(missing.values):
        axes[1].text(v + 1, i, str(v), va="center", fontsize=8)

    fig.tight_layout()
    return save(fig, "data_quality.png")


# ──────────────────────────────────────────────────────────────────────────────
# 4. FEATURE IMPORTANCE
# ──────────────────────────────────────────────────────────────────────────────

def plot_feature_importance() -> Path:
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEAT_PATH)
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )[:15]
    names, vals = zip(*importances)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [TEAL if i < 5 else ACCENT for i in range(len(names))]
    ax.barh(list(reversed(names)), list(reversed(vals)), color=list(reversed(colors)), alpha=0.85)
    ax.set_title("Top-15 Feature Importances (LightGBM)", fontweight="bold")
    ax.set_xlabel("Importance (split count)")
    fig.tight_layout()
    return save(fig, "feature_importance.png")


# ──────────────────────────────────────────────────────────────────────────────
# 5. VALIDATION METRICS BAR
# ──────────────────────────────────────────────────────────────────────────────

def plot_metrics() -> Path:
    metrics_path = ROOT / "val_metrics.json"
    with open(metrics_path) as f:
        metrics = json.load(f)

    labels = ["MAE ($)", "RMSE ($)", "R²", "MAPE (%)"]
    values = [metrics["MAE"], metrics["RMSE"], metrics["R2"] * 100, metrics["MAPE"]]
    display_vals = [metrics["MAE"], metrics["RMSE"], metrics["R2"], metrics["MAPE"]]

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for ax, label, val, display in zip(axes, labels, values, display_vals):
        ax.bar([label], [val], color=TEAL, alpha=0.85, width=0.5)
        ax.set_ylim(0, val * 1.3)
        if "R²" in label:
            ax.text(0, val + val * 0.05, f"{display:.4f}", ha="center", fontweight="bold")
        elif "MAPE" in label:
            ax.text(0, val + val * 0.05, f"{display:.2f}%", ha="center", fontweight="bold")
        else:
            ax.text(0, val + val * 0.05, f"${display:,.0f}", ha="center", fontweight="bold")
        ax.set_xticks([])
        ax.set_title(label, fontweight="bold", fontsize=11)

    fig.suptitle("Validation Set Performance (Time-Based 80/20 Split)", fontweight="bold", y=1.02)
    fig.tight_layout()
    return save(fig, "val_metrics.png")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Freight-Rate EDA — Generating Charts")
    print("=" * 60)

    print("\n[eda] Loading data ...")
    raw_df = load_raw(TRAIN_PATH)
    clean_df = clean(raw_df.copy(), is_train=False)
    print(f"  Raw rows: {len(raw_df):,}  |  Clean rows: {len(clean_df):,}")

    print("\n[eda] 1/5 Rate distribution ...")
    plot_rate_distribution(clean_df)

    print("[eda] 2/5 Temporal trend ...")
    plot_temporal_trend(clean_df)

    print("[eda] 3/5 Data quality ...")
    plot_data_quality(raw_df, clean_df)

    print("[eda] 4/5 Feature importance ...")
    plot_feature_importance()

    print("[eda] 5/5 Validation metrics ...")
    plot_metrics()

    print(f"\n[eda] All charts saved to {CHARTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
