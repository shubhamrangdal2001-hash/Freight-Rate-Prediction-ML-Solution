"""
tune.py
───────
Bayesian hyperparameter tuning (Optuna TPE) for both LightGBM and XGBoost.

For each model we run N_TRIALS Optuna trials on the same time-based 80/20
validation split, then train a final model with the best params found (using
early stopping). The winner is saved as model.joblib.

Usage
-----
  python -m src.tune

Outputs
-------
  model.joblib          - best model (LightGBM or XGBoost)
  feature_cols.joblib   - feature column list
  val_metrics.json      - winning model's metrics
  tuning_results.json   - best params + metrics for BOTH models
  model_comparison.json - head-to-head summary
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocess import prepare_train

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ──────────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "train-test.csv"
MODEL_PATH = ROOT / "model.joblib"
FEAT_PATH  = ROOT / "feature_cols.joblib"
METRICS_PATH   = ROOT / "val_metrics.json"
TUNING_PATH    = ROOT / "tuning_results.json"
COMPARISON_PATH = ROOT / "model_comparison.json"

N_TRIALS = 50   # trials per model
EARLY_STOP = 50 # early-stopping patience


# ──────────────────────────────────────────────────────────────────────────────
# EVALUATION HELPER
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-6))) * 100)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


# ──────────────────────────────────────────────────────────────────────────────
# LIGHTGBM TUNING
# ──────────────────────────────────────────────────────────────────────────────

def lgbm_objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "objective":         "regression_l1",
        "metric":            "mae",
        "verbosity":         -1,
        "n_jobs":            -1,
        "random_state":      42,
        "n_estimators":      2000,
        # --- tuned ---
        "num_leaves":        trial.suggest_int("num_leaves", 31, 255),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
        "feature_fraction":  trial.suggest_float("feature_fraction", 0.50, 1.0),
        "bagging_fraction":  trial.suggest_float("bagging_fraction", 0.50, 1.0),
        "bagging_freq":      trial.suggest_int("bagging_freq", 1, 10),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(EARLY_STOP, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )
    preds = model.predict(X_val)
    return float(mean_absolute_error(y_val, preds))


def tune_lgbm(X_train, y_train, X_val, y_val) -> tuple[dict, float]:
    print(f"\n[tune] LightGBM — running {N_TRIALS} Optuna trials ...")
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: lgbm_objective(trial, X_train, y_train, X_val, y_val),
        n_trials=N_TRIALS,
        show_progress_bar=True,
    )
    best = study.best_params
    best_mae = study.best_value
    print(f"  Best LightGBM MAE : ${best_mae:,.2f}")
    return best, best_mae


def train_final_lgbm(best_params, X_train, y_train, X_val, y_val):
    params = {
        "objective": "regression_l1",
        "metric":    "mae",
        "verbosity": -1,
        "n_jobs":    -1,
        "random_state": 42,
        "n_estimators": 3000,   # more room; early stopping will find optimal
        **best_params,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(EARLY_STOP, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    print(f"  LightGBM best iteration: {model.best_iteration_}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# XGBOOST TUNING
# ──────────────────────────────────────────────────────────────────────────────

def xgb_objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "objective":       "reg:absoluteerror",   # MAE loss
        "eval_metric":     "mae",
        "tree_method":     "hist",
        "device":          "cpu",
        "n_jobs":          -1,
        "random_state":    42,
        "n_estimators":    2000,
        # --- tuned ---
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
        "subsample":         trial.suggest_float("subsample", 0.50, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.50, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "gamma":             trial.suggest_float("gamma", 1e-4, 5.0, log=True),
    }
    model = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOP,
                              verbosity=0)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)
    preds = model.predict(X_val)
    return float(mean_absolute_error(y_val, preds))


def tune_xgb(X_train, y_train, X_val, y_val) -> tuple[dict, float]:
    print(f"\n[tune] XGBoost — running {N_TRIALS} Optuna trials ...")
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: xgb_objective(trial, X_train, y_train, X_val, y_val),
        n_trials=N_TRIALS,
        show_progress_bar=True,
    )
    best = study.best_params
    best_mae = study.best_value
    print(f"  Best XGBoost MAE  : ${best_mae:,.2f}")
    return best, best_mae


def train_final_xgb(best_params, X_train, y_train, X_val, y_val):
    params = {
        "objective":    "reg:absoluteerror",
        "eval_metric":  "mae",
        "tree_method":  "hist",
        "device":       "cpu",
        "n_jobs":       -1,
        "random_state": 42,
        "n_estimators": 3000,
        **best_params,
    }
    model = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOP,
                              verbosity=0)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False)
    print(f"  XGBoost best iteration: {model.best_iteration}")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# COMPARISON PRINTER
# ──────────────────────────────────────────────────────────────────────────────

def print_comparison(lgbm_m: dict, xgb_m: dict):
    w = 14
    sep = "-" * (w * 5 + 6)
    print("\n" + "=" * (w * 5 + 6))
    print("  MODEL COMPARISON (Validation Set — Time-Based 80/20 Split)")
    print("=" * (w * 5 + 6))
    header = f"{'Metric':<{w}}{'LightGBM':>{w}}{'XGBoost':>{w}}{'Better':>{w}}"
    print(header)
    print(sep)
    for key, fmt, lower_better in [
        ("MAE",  "${:,.2f}", True),
        ("RMSE", "${:,.2f}", True),
        ("R2",   "{:.4f}",   False),
        ("MAPE", "{:.2f}%",  True),
    ]:
        lv = lgbm_m[key]
        xv = xgb_m[key]
        lgbm_s = fmt.format(lv)
        xgb_s  = fmt.format(xv)
        if lower_better:
            winner = "LightGBM" if lv <= xv else "XGBoost"
        else:
            winner = "LightGBM" if lv >= xv else "XGBoost"
        print(f"{key:<{w}}{lgbm_s:>{w}}{xgb_s:>{w}}{winner:>{w}}")
    print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Hyperparameter Tuning — LightGBM vs XGBoost")
    print("=" * 60)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[tune] Preparing training data ...")
    X_train, y_train, X_val, y_val, feature_cols = prepare_train(
        TRAIN_PATH, val_frac=0.20
    )
    print(f"  X_train : {X_train.shape}  |  X_val : {X_val.shape}")

    # ── 2. Tune LightGBM ─────────────────────────────────────────────────────
    lgbm_best_params, lgbm_trial_mae = tune_lgbm(X_train, y_train, X_val, y_val)

    # ── 3. Tune XGBoost ──────────────────────────────────────────────────────
    xgb_best_params, xgb_trial_mae = tune_xgb(X_train, y_train, X_val, y_val)

    # ── 4. Train final models with best params ────────────────────────────────
    print("\n[tune] Training final LightGBM with best params ...")
    final_lgbm = train_final_lgbm(lgbm_best_params, X_train, y_train, X_val, y_val)
    lgbm_metrics = evaluate(y_val, np.maximum(final_lgbm.predict(X_val), 0))

    print("\n[tune] Training final XGBoost with best params ...")
    final_xgb = train_final_xgb(xgb_best_params, X_train, y_train, X_val, y_val)
    xgb_metrics = evaluate(y_val, np.maximum(final_xgb.predict(X_val), 0))

    # ── 5. Compare ────────────────────────────────────────────────────────────
    print_comparison(lgbm_metrics, xgb_metrics)

    # ── 6. Pick winner ────────────────────────────────────────────────────────
    lgbm_wins = lgbm_metrics["MAE"] <= xgb_metrics["MAE"]
    winner_name   = "LightGBM" if lgbm_wins else "XGBoost"
    winner_model  = final_lgbm if lgbm_wins else final_xgb
    winner_params = lgbm_best_params if lgbm_wins else xgb_best_params
    winner_metrics = lgbm_metrics if lgbm_wins else xgb_metrics
    runner_metrics = xgb_metrics if lgbm_wins else lgbm_metrics
    mae_improvement = abs(runner_metrics["MAE"] - winner_metrics["MAE"])

    print(f"\n  Winner : {winner_name}")
    print(f"  MAE    : ${winner_metrics['MAE']:,.2f}  (improvement over runner-up: ${mae_improvement:,.2f})")

    # ── 7. Persist ────────────────────────────────────────────────────────────
    joblib.dump(winner_model, MODEL_PATH)
    joblib.dump(feature_cols, FEAT_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump(winner_metrics, f, indent=2)

    tuning_results = {
        "lightgbm": {
            "best_params": lgbm_best_params,
            "trial_best_mae": lgbm_trial_mae,
            "final_metrics": lgbm_metrics,
        },
        "xgboost": {
            "best_params": xgb_best_params,
            "trial_best_mae": xgb_trial_mae,
            "final_metrics": xgb_metrics,
        },
    }
    with open(TUNING_PATH, "w") as f:
        json.dump(tuning_results, f, indent=2)

    comparison = {
        "winner": winner_name,
        "winner_mae": winner_metrics["MAE"],
        "winner_params": winner_params,
        "mae_improvement_over_runner_up": mae_improvement,
        "lightgbm_metrics": lgbm_metrics,
        "xgboost_metrics":  xgb_metrics,
    }
    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\n  model.joblib          -> {MODEL_PATH}")
    print(f"  feature_cols.joblib   -> {FEAT_PATH}")
    print(f"  val_metrics.json      -> {METRICS_PATH}")
    print(f"  tuning_results.json   -> {TUNING_PATH}")
    print(f"  model_comparison.json -> {COMPARISON_PATH}")
    print("\n  Next: python -m src.predict")
    print("=" * 60)


if __name__ == "__main__":
    main()
