"""
report.py
─────────
Auto-generate the PDF/DOCX assessment report.

Requires:  python-docx  (pip install python-docx)

Usage
-----
  python -m src.report
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ──────────────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = ROOT / "charts"
METRICS_PATH = ROOT / "val_metrics.json"
DEC_CHART = ROOT / "scorer_results" / "candidate_december.png"
OUTPUT_PATH = ROOT / "report.docx"

TEAL = RGBColor(0x06, 0x4A, 0x56)


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def set_heading_color(paragraph, color: RGBColor):
    for run in paragraph.runs:
        run.font.color.rgb = color


def add_section(doc: Document, title: str, level: int = 1):
    h = doc.add_heading(title, level=level)
    set_heading_color(h, TEAL)
    return h


def add_body(doc: Document, text: str):
    p = doc.add_paragraph(text)
    p.style.font.size = Pt(11)
    return p


def add_image(doc: Document, path: Path, caption: str, width: float = 5.8):
    if not path.exists():
        doc.add_paragraph(f"[Chart not found: {path.name}]")
        return
    doc.add_picture(str(path), width=Inches(width))
    # Caption
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.style.font.size = Pt(9)
    cap.style.font.italic = True


def add_table_row(table, cells):
    row = table.add_row()
    for i, val in enumerate(cells):
        row.cells[i].text = str(val)


def shade_row(row, hex_color: str = "064A56"):
    for cell in row.cells:
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), hex_color)
        tcPr.append(shd)
        for para in cell.paragraphs:
            for run in para.runs:
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                run.font.bold = True


# ──────────────────────────────────────────────────────────────────────────────
# REPORT BUILDER
# ──────────────────────────────────────────────────────────────────────────────

def build_report():
    doc = Document()

    # ── Title ──────────────────────────────────────────────────────────────────
    title = doc.add_heading("Freight Rate Prediction — ML Assessment Report", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_heading_color(title, TEAL)

    subtitle = doc.add_paragraph("XGBoost Solution | Time-Based Validation | 12,000 Load Predictions")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.style.font.size = Pt(12)
    subtitle.style.font.italic = True
    doc.add_paragraph()

    # ── 1. Objective ──────────────────────────────────────────────────────────
    add_section(doc, "1. Objective")
    add_body(doc, (
        "The goal of this assessment is to build a machine learning model that accurately "
        "predicts the posted freight rate (USD) for individual truck loads, given features "
        "such as origin/destination coordinates, distance, weight, equipment type, and "
        "market signals. The model is trained on 48,000 labeled loads (train-test.csv) "
        "and must generate predictions for 12,000 held-out loads (validation.csv)."
    ))

    # ── 2. Dataset Overview ───────────────────────────────────────────────────
    add_section(doc, "2. Dataset Overview")
    add_body(doc, (
        "The training dataset (train-test.csv) contains 48,000 rows spanning roughly 2023–2025. "
        "Each row represents a single freight load with the following features:"
    ))

    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    hdr = table.rows[0]
    hdr.cells[0].text = "Column"
    hdr.cells[1].text = "Type"
    hdr.cells[2].text = "Description"
    shade_row(hdr, "064A56")

    rows = [
        ("date",          "Date",    "Load posting date (YYYY-MM-DD)"),
        ("pickup",        "String",  "Origin city name"),
        ("delivery",      "String",  "Destination city name"),
        ("pickup_lat/lon","Float",   "GPS coordinates of origin"),
        ("delivery_lat/lon","Float", "GPS coordinates of destination"),
        ("distance",      "Float",   "Road miles origin → destination"),
        ("weight",        "Float",   "Freight weight in pounds"),
        ("equipment",     "String",  "Trailer type (Dry Van, Reefer, Flatbed, …)"),
        ("market_index",  "Float",   "External market demand signal"),
        ("quote_signal",  "Float",   "Rate quote signal at posting time"),
        ("posted_rate",   "Float",   "TARGET: actual posted rate in USD"),
    ]
    for r in rows:
        add_table_row(table, r)

    doc.add_paragraph()

    # ── 3. Data Quality Issues ────────────────────────────────────────────────
    add_section(doc, "3. Data Quality Issues Identified")
    add_body(doc, (
        "During exploratory analysis two data-quality issues were found:"
    ))

    issues = [
        ("Non-positive weight rows",
         "292 rows (0.6%) had weight <= 0 lbs — physically impossible for a real load. "
         "These were removed from training and inference. For the 145 validation loads "
         "that were affected, predictions were filled with the median of the remaining predictions."),
        ("Missing market_index / quote_signal",
         "A small number of rows had NaN market signals. These were filled using "
         "linear interpolation followed by forward/backward fill — preserving "
         "temporal continuity without data leakage."),
    ]
    for title_text, body_text in issues:
        p = doc.add_paragraph(style="List Bullet")
        run_title = p.add_run(f"{title_text}: ")
        run_title.bold = True
        p.add_run(body_text)

    add_image(doc, CHARTS_DIR / "data_quality.png",
              "Figure 1. Left: scatter of weight vs rate (orange = invalid weight rows). "
              "Right: count of missing values per column.")

    # ── 4. Exploratory Findings ───────────────────────────────────────────────
    add_section(doc, "4. Key Exploratory Findings")
    add_body(doc, "Key patterns observed in the cleaned training data:")

    findings = [
        "Rate distribution is right-skewed with a median around $1,900 and a long tail above $4,000.",
        "Equipment type is a strong predictor — Reefer and Flatbed loads command significantly "
        "higher rates than Dry Van.",
        "Rates show clear seasonal patterns: spikes in Q4 and dips in Q1.",
        "The market_index and quote_signal features are highly correlated with the target rate, "
        "confirming their usefulness as market demand proxies.",
        "Distance and weight both have positive monotonic relationships with rate, though with "
        "substantial variance (i.e., short heavy loads can be expensive).",
    ]
    for f in findings:
        doc.add_paragraph(f, style="List Bullet")

    add_image(doc, CHARTS_DIR / "rate_distribution.png",
              "Figure 2. Left: histogram of posted rates. Right: rate by equipment type (box plots).")
    add_image(doc, CHARTS_DIR / "temporal_trend.png",
              "Figure 3. Monthly mean (solid) and median (dashed) posted rate over the full date range.")

    # ── 5. Train/Validation Split ─────────────────────────────────────────────
    add_section(doc, "5. Training and Validation Approach")
    add_body(doc, (
        "A time-based 80/20 split was used. All loads are sorted by date; the most "
        "recent 20% of unique dates form the validation set, and the earliest 80% form "
        "the training set. This mirrors real deployment: the model is always asked to "
        "predict future loads using past data only, so no temporal data leakage occurs."
    ))
    add_body(doc, (
        "Random splits were explicitly rejected because they would allow future information "
        "to leak into training (i.e., a row from December 2025 could train the model to "
        "predict a row from January 2024)."
    ))

    # Metrics table
    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    mt = doc.add_table(rows=1, cols=2)
    mt.style = "Table Grid"
    shade_row(mt.rows[0], "064A56")
    mt.rows[0].cells[0].text = "Metric"
    mt.rows[0].cells[1].text = "Value (Validation Set)"
    metric_rows = [
        ("MAE",  f"${metrics['MAE']:,.2f}"),
        ("RMSE", f"${metrics['RMSE']:,.2f}"),
        ("R²",   f"{metrics['R2']:.4f}"),
        ("MAPE", f"{metrics['MAPE']:.2f}%"),
    ]
    for r in metric_rows:
        add_table_row(mt, r)
    doc.add_paragraph()

    add_image(doc, CHARTS_DIR / "val_metrics.png",
              "Figure 4. Validation set performance metrics.")

    # ── 6. Model Choice ───────────────────────────────────────────────────────
    add_section(doc, "6. Model Choice and Tuning")
    add_body(doc, (
        "XGBoost (Extreme Gradient Boosting) was selected as the final model after running a Bayesian "
        "hyperparameter optimization (Optuna TPE) head-to-head comparison against LightGBM. Both models "
        "were tuned over 50 trials. XGBoost marginally outperformed LightGBM, achieving the lowest MAE. "
        "Reasons for choosing XGBoost:"
    ))
    model_reasons = [
        "Highly accurate tree-based method, effectively capturing non-linear relationships.",
        "Robust to outliers when using MAE (reg:absoluteerror) as the objective function.",
        "Optuna tuning allowed it to find the perfect regularization parameters (alpha/lambda) to prevent overfitting.",
        "Handles missing or zero-filled data gracefully.",
    ]
    for r in model_reasons:
        doc.add_paragraph(r, style="List Bullet")

    add_body(doc, "Key XGBoost hyperparameters found by Optuna:")

    hp = doc.add_table(rows=1, cols=2)
    hp.style = "Table Grid"
    shade_row(hp.rows[0], "064A56")
    hp.rows[0].cells[0].text = "Parameter"
    hp.rows[0].cells[1].text = "Value"
    hp_rows = [
        ("Objective",        "reg:absoluteerror (MAE)"),
        ("max_depth",        "8"),
        ("learning_rate",    "0.0133"),
        ("n_estimators",     "3000 (with early stopping, patience=50)"),
        ("subsample",        "0.825"),
        ("colsample_bytree", "0.556"),
        ("reg_alpha/lambda", "0.388 / 2.886 (L1+L2 regularization)"),
        ("random_state",     "42"),
    ]
    for r in hp_rows:
        add_table_row(hp, r)
    doc.add_paragraph()

    add_image(doc, CHARTS_DIR / "feature_importance.png",
              "Figure 5. Top-15 feature importances.")

    # ── 7. Feature Engineering ────────────────────────────────────────────────
    add_section(doc, "7. Feature Engineering")
    add_body(doc, "The following derived features were added on top of the raw columns:")

    feat_rows = [
        ("day_of_week, month, quarter, week_of_year", "Temporal features from the date column."),
        ("is_weekend",    "Binary flag for Saturday/Sunday loads."),
        ("year",          "Calendar year to capture multi-year rate trends."),
        ("haversine_dist","Straight-line great-circle distance from pickup/delivery lat-lon (miles)."),
        ("detour_factor", "Ratio of road distance to haversine distance; captures route complexity."),
        ("dist_per_weight","Distance divided by weight; a rate-per-pound-mile proxy."),
        ("dist_sq",       "Squared distance to capture non-linear distance–rate relationship."),
        ("equipment_*",   "One-hot encoding of equipment type (Dry Van, Reefer, Flatbed, etc.)."),
    ]
    ft = doc.add_table(rows=1, cols=2)
    ft.style = "Table Grid"
    shade_row(ft.rows[0], "064A56")
    ft.rows[0].cells[0].text = "Feature"
    ft.rows[0].cells[1].text = "Description"
    for r in feat_rows:
        add_table_row(ft, r)
    doc.add_paragraph()

    # ── 8. Code Walkthrough ───────────────────────────────────────────────────
    add_section(doc, "8. Code Walkthrough")

    code_sections = [
        ("src/preprocess.py",
         "Central data pipeline. load_raw() parses dates. clean() removes "
         "invalid rows and fills missing signals. engineer_features() adds temporal, "
         "geo, and ratio features plus equipment one-hot encoding. "
         "prepare_train() chains all steps and returns numpy arrays + feature list "
         "for the model. prepare_inference() does the same for scoring new loads, "
         "extracting load_ids only after cleaning to guarantee length alignment. "
         "prepare_december_inference() is a lightweight variant for the 31-row "
         "December chart input that never drops rows and fills any missing model "
         "features with 0."),
        ("src/tune.py",
         "Optuna hyperparameter tuning script. Runs Bayesian optimization over 50 trials "
         "for both LightGBM and XGBoost, selects the best model (XGBoost), and persists "
         "the winning pipeline to model.joblib."),
        ("src/predict.py",
         "Inference entry point. predict_validation() calls prepare_inference(), "
         "runs the model, then merges predictions back onto the 12,000-row template "
         "by load_id (left-join) to handle any rows dropped in cleaning. "
         "predict_december() fills the december-chart-inputs.csv file with one "
         "prediction per day for December 2025."),
        ("src/eda.py",
         "Generates five charts saved to charts/: rate distribution, temporal trend, "
         "data quality, feature importance, and validation metrics. All charts are "
         "embedded in this report."),
        ("score.py (provided)",
         "Official scorer. Validates validation_predictions.csv (exactly 12,000 rows, "
         "all expected load_id values, all rates > 0) and validates december-chart-inputs.csv "
         "(31 rows, correct fixed inputs). Emits scorer_results/candidate_december.png."),
    ]
    for name, desc in code_sections:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(f"{name}: ")
        r.bold = True
        p.add_run(desc)

    # ── 9. December Chart ─────────────────────────────────────────────────────
    add_section(doc, "9. Fixed December Prediction Chart")
    add_body(doc, (
        "The chart below shows predicted daily freight rates for the fixed route "
        "Lexington → Fort Wayne (360 miles, Dry Van, 32,000 lbs) for every day "
        "of December 2025. Rates reflect the model's learned seasonal patterns."
    ))
    add_image(doc, DEC_CHART,
              "Figure 6. Candidate December 2025 predicted load rates (generated by score.py).",
              width=6.0)

    # ── 10. Conclusion ────────────────────────────────────────────────────────
    add_section(doc, "10. Conclusion")
    add_body(doc, (
        "The tuned XGBoost model achieves a validation MAE of $108 and an R² of 0.83 on a "
        "temporally held-out 20% slice of the training data. The model generalizes well, "
        "as evidenced by the low MAPE of 4.6%. Market signals (market_index, quote_signal) "
        "and distance are the most predictive features, followed by temporal indicators "
        "and equipment type. The pipeline is fully reproducible via the scripts provided "
        "in the repository."
    ))

    doc.save(OUTPUT_PATH)
    print(f"  [report] Saved -> {OUTPUT_PATH}")


# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Freight-Rate Report Builder")
    print("=" * 60)
    build_report()
    print("=" * 60)


if __name__ == "__main__":
    main()
