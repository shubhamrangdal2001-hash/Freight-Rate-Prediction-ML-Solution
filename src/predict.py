"""
predict.py
──────────
Load the trained model and generate predictions for every row in
validation.csv. Writes validation_predictions.csv in the format
expected by the assessment.

Also generates predictions for december-chart-inputs.csv so that
score.py can produce the candidate December chart.

Usage
-----
  python -m src.predict
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocess import prepare_inference, prepare_december_inference

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "model.joblib"
FEAT_PATH = ROOT / "feature_cols.joblib"

VAL_PATH = ROOT / "validation.csv"
TEMPLATE_PATH = ROOT / "validation-predictions-template.csv"
OUTPUT_PATH = ROOT / "validation_predictions.csv"

DEC_INPUT_PATH = ROOT / "december-chart-inputs.csv"


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def load_model_and_features():
    print("[predict] Loading model and feature list ...")
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEAT_PATH)
    print(f"  Features: {len(feature_cols)}")
    return model, feature_cols


def predict_validation(model, feature_cols: list[str]) -> pd.DataFrame:
    """
    Run inference on validation.csv and merge back onto the 12,000-row template.
    Any load_id dropped during cleaning (weight <= 0) gets the global median rate
    so the output always has exactly 12,000 rows.
    """
    print(f"\n[predict] Running inference on {VAL_PATH.name} ...")
    X, load_ids = prepare_inference(VAL_PATH, feature_cols)
    preds = model.predict(X)
    preds = np.maximum(preds, 1.0)   # rates must be positive

    # Build a predictions frame for the rows that survived cleaning
    cleaned_preds = pd.DataFrame({"load_id": load_ids.values, "predicted_rate": preds})

    # Left-join onto the template to preserve all 12,000 IDs in original order
    template = pd.read_csv(TEMPLATE_PATH)
    results = template[["load_id"]].merge(cleaned_preds, on="load_id", how="left")

    # Fill any row that was dropped in cleaning with the median of surviving preds
    if results["predicted_rate"].isna().sum() > 0:
        fill_value = float(np.median(preds))
        n_missing = results["predicted_rate"].isna().sum()
        print(f"  [warn] {n_missing} load_ids had no prediction (dropped in cleaning).")
        print(f"  [warn] Filling with median rate: ${fill_value:,.2f}")
        results["predicted_rate"] = results["predicted_rate"].fillna(fill_value)

    results.to_csv(OUTPUT_PATH, index=False)
    print(f"  [info] Saved {len(results):,} predictions -> {OUTPUT_PATH}")
    return results


def predict_december(model, feature_cols: list[str]) -> None:
    """
    Run inference on december-chart-inputs.csv (31 rows, no lat/lon/market cols).
    Fills the predicted_rate column in-place and saves back to the same file,
    which is what score.py expects.
    """
    if not DEC_INPUT_PATH.exists():
        print(f"\n  [warn] {DEC_INPUT_PATH.name} not found — skipping December chart.")
        return

    print(f"\n[predict] Running inference on {DEC_INPUT_PATH.name} ...")
    X, original_df = prepare_december_inference(DEC_INPUT_PATH, feature_cols)
    preds = model.predict(X)
    preds = np.maximum(preds, 1.0)

    # score.py requires exactly these 7 columns in this order:
    # pickup, delivery, distance, equipment, weight, date, predicted_rate
    out = original_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out["predicted_rate"] = preds
    out.to_csv(DEC_INPUT_PATH, index=False)
    print(f"  [info] December predictions saved -> {DEC_INPUT_PATH}")
    print(f"  Rate range: ${preds.min():,.2f} - ${preds.max():,.2f}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Freight-Rate Prediction -- Inference")
    print("=" * 60)

    model, feature_cols = load_model_and_features()

    # 1. Validation predictions (12,000 rows)
    val_results = predict_validation(model, feature_cols)
    print(
        f"  Rate range : ${val_results['predicted_rate'].min():,.2f}"
        f" - ${val_results['predicted_rate'].max():,.2f}"
    )
    print(f"  Mean rate  : ${val_results['predicted_rate'].mean():,.2f}")

    # 2. December chart predictions (31 rows)
    predict_december(model, feature_cols)

    print("\n" + "=" * 60)
    print("  Inference complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
