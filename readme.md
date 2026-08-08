# Freight Rate Prediction — ML Solution

See `freight-rate-ml-assessment.pdf` for the full assessment instructions.

## Setup

```bash
pip install -r requirements.txt
```

## Run Instructions

### 1. Train the model

```bash
python -m src.train
```

Outputs: `model.joblib`, `feature_cols.joblib`, `val_metrics.json`

### 2. Generate predictions

```bash
python -m src.predict
```

Outputs:
- `validation_predictions.csv` — 12,000 rows with `load_id, predicted_rate`
- `december-chart-inputs.csv` — 31 rows filled with `predicted_rate`

### 3. Validate and generate the December chart

```bash
python score.py --predictions validation_predictions.csv --december-predictions december-chart-inputs.csv
```

Output: `scorer_results/candidate_december.png`

### 4. Generate EDA charts (optional)

```bash
python -m src.eda
```

Output: `charts/` directory with 5 PNG charts

### 5. Build the report (optional)

```bash
python -m src.report
```

Output: `report.docx`

## Project Structure

```
├── src/
│   ├── __init__.py
│   ├── preprocess.py   # Data loading, cleaning, feature engineering
│   ├── train.py        # LightGBM training + evaluation
│   ├── predict.py      # Inference on validation.csv + december inputs
│   ├── eda.py          # EDA chart generation
│   └── report.py       # DOCX report builder
├── charts/             # Generated EDA charts
├── scorer_results/     # score.py output (candidate_december.png)
├── model.joblib        # Trained LightGBM model
├── feature_cols.joblib # Feature column list
├── val_metrics.json    # Validation metrics (MAE, RMSE, R², MAPE)
├── validation_predictions.csv  # Final predictions (12,000 rows)
├── december-chart-inputs.csv   # December chart data (31 rows filled)
├── report.docx         # Assessment report
├── requirements.txt
└── score.py            # Provided scorer
```

## Validation Results (Winning Model: XGBoost)

| Metric | Baseline LightGBM | Tuned LightGBM | Tuned XGBoost (Best) |
|--------|------------------|----------------|----------------------|
| **MAE**  | $111.43          | $109.09        | **$108.06**          |
| **RMSE** | $637.31          | $636.57        | **$636.01**          |
| **R²**   | 0.8256           | 0.8260         | **0.8263**           |
| **MAPE** | 4.69%            | 4.62%          | **4.59%**            |

Split: time-based 80/20 (most recent 20% of dates held out as validation).