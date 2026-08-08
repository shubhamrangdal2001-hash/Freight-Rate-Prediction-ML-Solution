"""
train.py
────────
Train a LightGBM regression model on the freight-rate dataset,
evaluate on the time-based held-out validation set, and persist
the model artefact.

Usage
-----
  python -m src.train

Outputs
-------
  model.joblib          – serialised LightGBM pipeline
  feature_cols.joblib   – ordered list of feature column names
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocess import prepare_train

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT
TRAIN_PATH = DATA_DIR / "train-test.csv"
MODEL_PATH = ROOT / "model.joblib"
FEAT_PATH = ROOT / "feature_cols.joblib"
METRICS_PATH = ROOT / "val_metrics.json"

# ──────────────────────────────────────────────────────────────────────────────
# LGBM HYPER-PARAMETERS
# ──────────────────────────────────────────────────────────────────────────────
LGBM_PARAMS = {
    "objective": "regression_l1",   # MAE loss — robust to outliers
    "metric": "mae",
    "num_leaves": 127,
    "learning_rate": 0.05,
    "feature_fraction": 0.80,
    "bagging_fraction": 0.80,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "n_estimators": 2000,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1,
}


# ──────────────────────────────────────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-6))) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Freight-Rate Prediction — Model Training")
    print("=" * 60)

    # ── 1. Load & prepare data ─────────────────────────────────────────────────
    X_train, y_train, X_val, y_val, feature_cols = prepare_train(
        TRAIN_PATH, val_frac=0.20
    )
    print(f"\n  X_train : {X_train.shape}  |  X_val : {X_val.shape}")
    print(f"  Features : {len(feature_cols)}")

    # ── 2. Train LightGBM with early stopping ──────────────────────────────────
    print("\n[train] Fitting LightGBM …")
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    print(f"  Best iteration : {model.best_iteration_}")

    # ── 3. Evaluate ────────────────────────────────────────────────────────────
    print("\n[evaluate] Computing metrics on validation set …")
    y_pred = model.predict(X_val)
    metrics = evaluate(y_val, y_pred)
    print(f"  RMSE  : ${metrics['RMSE']:,.2f}")
    print(f"  MAE   : ${metrics['MAE']:,.2f}")
    print(f"  R²    : {metrics['R2']:.4f}")
    print(f"  MAPE  : {metrics['MAPE']:.2f}%")

    # ── 4. Feature importance ──────────────────────────────────────────────────
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\n  Top 10 features:")
    for fname, fimp in importances[:10]:
        print(f"    {fname:<30}  {fimp:>8.0f}")

    # ── 5. Persist artefacts ───────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_cols, FEAT_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  [info] Model saved  -> {MODEL_PATH}")
    print(f"  [info] Features saved -> {FEAT_PATH}")
    print(f"  [info] Metrics saved  -> {METRICS_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
