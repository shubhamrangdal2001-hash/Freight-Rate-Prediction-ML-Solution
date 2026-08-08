# Freight Rate Prediction — ML Solution

A machine learning solution for spot market freight rate prediction, complete with automated feature engineering, model training, Optuna hyperparameter tuning across multiple gradient boosted models (LightGBM and XGBoost), validation scoring, EDA visualization generation, and automated report compilation.

See `freight-rate-ml-assessment.pdf` for full assessment instructions and requirements.

---

## 🚀 Quick Start & Setup

### Prerequisites & Dependencies
Ensure Python 3.9+ is installed. Install all required dependencies via pip:

```bash
pip install -r requirements.txt
```

---

## 🛠️ Step-by-Step Run Instructions

### 1. Train Baseline Model (LightGBM)
Train the initial baseline LightGBM model with time-based 80/20 train/validation split:
```bash
python -m src.train
```
**Outputs:**
- `model.joblib` — Trained baseline LightGBM model pipeline
- `feature_cols.joblib` — Serialized list of feature column names
- `val_metrics.json` — Validation metrics (MAE, RMSE, R², MAPE)

---

### 2. Hyperparameter Tuning & Model Selection (Optuna)
Run 50-trial Bayesian hyperparameter optimization (Optuna TPE) across both **LightGBM** and **XGBoost** models on the time-based validation split:
```bash
python -m src.tune
```
**Outputs:**
- `model.joblib` — Serialized winning model artefact (Tuned XGBoost)
- `feature_cols.joblib` — Ordered list of feature column names
- `val_metrics.json` — Winning model's validation metrics
- `tuning_results.json` — Best parameters & metrics for both candidate models
- `model_comparison.json` — Head-to-head comparison summary between LightGBM & XGBoost

---

### 3. Generate Predictions & Submission Artefacts
Load the winning model (`model.joblib`) to run inference on `validation.csv` (12,000 load IDs) and update `december-chart-inputs.csv`:
```bash
python -m src.predict
```
**Outputs:**
- `validation_predictions.csv` — 12,000 rows formatted with `load_id, predicted_rate`
- `december-chart-inputs.csv` — 31 daily rows populated with predicted December freight rates

---

### 4. Validate & Generate December Benchmark Chart
Execute the provided scorer to evaluate prediction formatting and generate the final candidate benchmark chart for December:
```bash
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
```
**Outputs:**
- `scorer_results/candidate_december.png` — December rate prediction chart vs reference baseline

---

### 5. Generate EDA Charts (Optional)
Produce 5 exploratory data analysis plots analyzing rate distributions, distance relationships, weight dynamics, equipment types, and time-series trends:
```bash
python -m src.eda
```
**Outputs:**
- `charts/` — Directory containing high-resolution EDA PNG visualizations

---

### 6. Build Executive Summary Report (Optional)
Generate the automated docx assessment report including model performance, feature engineering methodology, and market analysis:
```bash
python -m src.report
```
**Outputs:**
- `report.docx` — Complete assessment report formatted as a Word document

---

## 📊 Model Performance Comparison

Evaluated on a strict **time-based 80/20 split** (holding out the most recent 20% of historical dates to simulate real-world production forecasting):

| Model Architecture | MAE ($) | RMSE ($) | R² Score | MAPE (%) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline LightGBM** | $111.43 | $637.31 | 0.8256 | 4.69% | Baseline |
| **Tuned LightGBM** | $109.09 | $636.57 | 0.8260 | 4.62% | Runner-up |
| **Tuned XGBoost** | **$108.06** | **$636.01** | **0.8263** | **4.59%** | **Winner (Deployed)** |

*The tuned XGBoost model achieved the lowest Mean Absolute Error ($108.06) and best overall R² fit (0.8263).*

---

## 💡 Key Feature Engineering

All transformations are defined and documented in [`feature_engineering.md`](file:///d:/MLEngineer_task/feature_engineering.md) and executed in [`src/preprocess.py`](file:///d:/MLEngineer_task/src/preprocess.py):

- 🌐 **Geospatial & Distance**: Vectorized **Haversine** great-circle distance calculation, plus non-linear **Detour Factor** ($\text{distance} / \text{haversine\_dist}$).
- ⚖️ **Density Proxies**: Distance-to-Weight payload ratio (`dist_per_weight`) and quadratic distance transformation (`dist_sq`).
- 📅 **Temporal Extractions**: Calendar features including day of week, day of year, week of year, month, quarter, year, and weekend flags.
- 🚚 **Equipment Encoding**: One-hot encoding of trailer types (Dry Van, Reefer, Flatbed, etc.).
- 🧹 **Market Signal Imputation**: Temporal linear interpolation and boundary backfilling for `market_index` and `quote_signal`.

---

## 📁 Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── preprocess.py       # Data cleaning, feature engineering & temporal split
│   ├── train.py            # Baseline LightGBM training script
│   ├── tune.py             # Optuna Bayesian hyperparameter optimization (LGBM & XGBoost)
│   ├── predict.py          # Batch inference for validation & December chart predictions
│   ├── eda.py              # Automated exploratory data analysis chart generator
│   └── report.py           # DOCX report compilation script
├── charts/                 # Generated EDA PNG charts
├── scorer_results/         # Output directory for score.py (candidate_december.png)
├── feature_engineering.md  # Detailed mathematical definitions & formulas
├── model.joblib            # Deployed winning model pipeline (Tuned XGBoost)
├── feature_cols.joblib     # Serialized list of active feature columns
├── val_metrics.json        # Validation metrics for deployed model
├── tuning_results.json     # Detailed Optuna search results for all models
├── model_comparison.json   # Comparative metrics & hyperparameter details
├── validation_predictions.csv  # Final predicted rates for 12,000 test loads
├── december-chart-inputs.csv   # Populated December rate predictions (31 days)
├── report.docx             # Executive summary assessment report
├── score.py                # Validation script provided by assessment
└── requirements.txt        # Python package dependencies
```