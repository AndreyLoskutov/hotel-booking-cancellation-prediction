"""Final test-set evaluation and plot generation.

Run AFTER training:
    python -m src.evaluation
    # or
    make evaluate

This module intentionally does NOT run during `make train`.
The test set is touched exactly once - here - to produce unbiased metrics.
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    DATA_RAW,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    SEGMENT_ERROR_PATH,
)
from src.preprocessing import clean_data, load_data, split_data

plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _load_threshold() -> float:
    """Read the optimal threshold saved during training."""
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as fh:
            return float(json.load(fh).get("threshold", 0.5))
    return 0.5


def _save_fig(name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Individual plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(pipeline, X_test, y_test, threshold: float) -> None:
    """Confusion matrix at the optimal decision threshold."""
    probas = pipeline.predict_proba(X_test)[:, 1]
    preds = (probas >= threshold).astype(int)
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Not Canceled", "Canceled"], cmap="Blues"
    )
    disp.ax_.set_title(f"Confusion Matrix (threshold = {threshold:.2f})")
    _save_fig("confusion_matrix.png")


def plot_roc_curve(pipeline, X_test, y_test) -> None:
    """ROC curve with AUC annotation."""
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title("ROC Curve - Test Set")
    _save_fig("roc_curve.png")


def plot_precision_recall_curve(pipeline, X_test, y_test) -> None:
    """Precision-Recall curve (more informative than ROC for imbalanced data)."""
    PrecisionRecallDisplay.from_estimator(pipeline, X_test, y_test)
    plt.title("Precision-Recall Curve - Test Set")
    _save_fig("precision_recall_curve.png")


def plot_calibration_curve(pipeline, X_test, y_test) -> None:
    """Calibration curve - are predicted probabilities trustworthy?

    The Streamlit app displays raw probabilities to users.
    A well-calibrated model means a predicted 70 % risk truly corresponds
    to ~70 % cancellation rate in practice.
    """
    probas = pipeline.predict_proba(X_test)[:, 1]
    fraction_pos, mean_predicted = calibration_curve(y_test, probas, n_bins=10)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(mean_predicted, fraction_pos, "s-", label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve - Test Set")
    ax.legend()
    _save_fig("calibration_curve.png")


def plot_feature_importance(pipeline, feature_names: list[str]) -> None:
    """Bar chart of feature importances (tree-based models only).

    Falls back to coefficient magnitudes for linear models.
    """
    model = pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature Importances"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        title = "Feature Importances (|coefficient|)"
    else:
        print("  [skip] Model does not expose feature importances.")
        return

    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.35)))
    ax.barh(
        [feature_names[i] for i in idx],
        importances[idx],
        color="steelblue",
    )
    ax.set_xlabel("Importance")
    ax.set_title(title)
    _save_fig("feature_importance.png")


def plot_lift_chart(pipeline, X_test, y_test) -> None:
    """Cumulative lift chart.

    Shows what fraction of all cancellations are captured when targeting
    the top-k % of bookings by predicted risk score.
    A perfect model captures all cancellations in the top fraction equal
    to the base rate; a random model is the diagonal.
    """
    probas = pipeline.predict_proba(X_test)[:, 1]
    df = pd.DataFrame({"proba": probas, "actual": y_test.values})
    df = df.sort_values("proba", ascending=False).reset_index(drop=True)
    df["cumulative_cancellations"] = df["actual"].cumsum()
    df["pct_bookings"] = (df.index + 1) / len(df)
    df["pct_cancellations"] = df["cumulative_cancellations"] / df["actual"].sum()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["pct_bookings"], df["pct_cancellations"], label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Random baseline")
    ax.set_xlabel("Fraction of bookings targeted (by risk score)")
    ax.set_ylabel("Fraction of cancellations captured")
    ax.set_title("Cumulative Lift Chart - Test Set")
    ax.legend()

    # Annotate top-30 % lift
    idx_30 = int(0.30 * len(df))
    lift_30 = df.loc[idx_30, "pct_cancellations"]
    ax.annotate(
        f"Top 30 % bookings\ncapture {lift_30:.0%} of cancellations",
        xy=(0.30, lift_30),
        xytext=(0.45, lift_30 - 0.10),
        arrowprops=dict(arrowstyle="->"),
        fontsize=10,
    )
    _save_fig("lift_chart.png")


def plot_shap_summary(pipeline, X_test) -> None:
    """SHAP beeswarm and waterfall plots for the final model.

    Requires the ``shap`` package (``pip install shap``).
    If SHAP is unavailable, prints a TODO and skips gracefully.
    """
    try:
        import shap
    except ImportError:
        print(
            "  [TODO] shap not installed - skipping SHAP plots.\n"
            "  Run `pip install shap` and re-run `make evaluate`."
        )
        return

    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_test)

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_transformed)

        # Beeswarm (summary)
        plt.figure()
        shap.plots.beeswarm(shap_values, show=False, max_display=15)
        plt.title("SHAP Beeswarm - Feature Impact on Cancellation Risk")
        _save_fig("shap_beeswarm.png")

        # Waterfall - highest-risk booking
        idx_high = int(np.argmax(shap_values.values.sum(axis=1)))
        plt.figure()
        shap.plots.waterfall(shap_values[idx_high], show=False)
        plt.title("SHAP Waterfall - Highest-Risk Booking")
        _save_fig("shap_waterfall_high_risk.png")

        # Waterfall - lowest-risk booking
        idx_low = int(np.argmin(shap_values.values.sum(axis=1)))
        plt.figure()
        shap.plots.waterfall(shap_values[idx_low], show=False)
        plt.title("SHAP Waterfall - Lowest-Risk Booking")
        _save_fig("shap_waterfall_low_risk.png")

        print("  SHAP plots generated successfully.")

    except Exception as exc:
        print(f"  [warn] SHAP plot generation failed: {exc}")
        print("  Falling back to feature importance plot only.")


def _safe_rate(numerator: int, denominator: int) -> float:
    """Return a rounded rate while handling empty denominators."""
    if denominator == 0:
        return 0.0
    return round(float(numerator / denominator), 4)


def _segment_error_table(df: pd.DataFrame, segment_col: str) -> list[dict]:
    """Summarize TP/FP/FN/TN counts for one segment column."""
    rows = []
    grouped = df.groupby(segment_col, observed=True, dropna=False)

    for segment, group in grouped:
        actual = group["actual"].to_numpy()
        predicted = group["predicted"].to_numpy()
        tp = int(((predicted == 1) & (actual == 1)).sum())
        fp = int(((predicted == 1) & (actual == 0)).sum())
        fn = int(((predicted == 0) & (actual == 1)).sum())
        tn = int(((predicted == 0) & (actual == 0)).sum())

        rows.append(
            {
                "segment": str(segment),
                "n_bookings": int(len(group)),
                "avg_score": round(float(group["proba"].mean()), 4),
                "cancellation_rate": round(float(group["actual"].mean()), 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": _safe_rate(tp, tp + fp),
                "recall": _safe_rate(tp, tp + fn),
                "false_positive_rate": _safe_rate(fp, fp + tn),
                "false_negative_rate": _safe_rate(fn, fn + tp),
            }
        )

    return sorted(rows, key=lambda row: row["n_bookings"], reverse=True)


def build_segment_error_analysis(X_test, y_test, probas, preds) -> dict:
    """Build segment-level FP/FN breakdowns for reviewer-visible error analysis."""
    error_df = X_test.copy()
    error_df["actual"] = y_test.to_numpy()
    error_df["predicted"] = preds
    error_df["proba"] = probas
    error_df["lead_time_bucket"] = pd.cut(
        error_df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=["0-7", "8-30", "31-90", "91-180", "181-365", "366+"],
    )
    error_df["risk_tier"] = pd.cut(
        error_df["proba"],
        bins=[-0.001, 0.35, 0.65, 1.001],
        labels=["Low (<35%)", "Medium (35-64%)", "High (>=65%)"],
    )
    error_df["probability_band"] = pd.cut(
        error_df["proba"],
        bins=[-0.001, 0.20, 0.40, 0.60, 0.80, 1.001],
        labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
    )

    return {
        "market_segment_type": _segment_error_table(
            error_df,
            "market_segment_type",
        ),
        "lead_time_bucket": _segment_error_table(error_df, "lead_time_bucket"),
        "risk_tier": _segment_error_table(error_df, "risk_tier"),
        "probability_band": _segment_error_table(error_df, "probability_band"),
    }


# ---------------------------------------------------------------------------
# Full evaluation (main entry point)
# ---------------------------------------------------------------------------

def full_evaluation(data_path=DATA_RAW) -> dict:
    """Load data + model, run test-set evaluation, generate all plots.

    Parameters
    ----------
    data_path : Path or str
        Path to the raw CSV.

    Returns
    -------
    dict
        Dictionary of test-set metrics.
    """
    print("=== Hotel Booking Cancellation - Test-Set Evaluation ===\n")

    # Load model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Run `make train` first."
        )
    pipeline = joblib.load(MODEL_PATH)
    threshold = _load_threshold()
    print(f"  Model loaded from {MODEL_PATH}")
    print(f"  Decision threshold: {threshold}")

    # Load data
    df = load_data(data_path)
    df = clean_data(df)
    _, _, X_test, _, _, y_test = split_data(df)

    # Metrics
    probas = pipeline.predict_proba(X_test)[:, 1]
    preds = (probas >= threshold).astype(int)

    test_metrics = {
        "test_f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "test_auc": round(float(roc_auc_score(y_test, probas)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, probas)), 4),
        "test_precision": round(
            float(precision_score(y_test, preds, zero_division=0)), 4
        ),
        "test_recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
    }
    print(f"\n  Test metrics: {test_metrics}")

    # Persist back into metrics.json
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as fh:
            saved = json.load(fh)
        saved.update(test_metrics)
        saved["segment_error_analysis_artifact"] = "reports/segment_error_analysis.json"
        with open(METRICS_PATH, "w") as fh:
            json.dump(saved, fh, indent=2)
        print(f"  Updated {METRICS_PATH}")

    segment_error_analysis = build_segment_error_analysis(
        X_test,
        y_test,
        probas,
        preds,
    )
    SEGMENT_ERROR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SEGMENT_ERROR_PATH, "w") as fh:
        json.dump(segment_error_analysis, fh, indent=2)
    print(f"  Segment error analysis -> {SEGMENT_ERROR_PATH}")

    # Feature names after one-hot encoding
    preprocessor = pipeline.named_steps["preprocessor"]
    cat_names = list(preprocessor.named_transformers_["cat"].get_feature_names_out())
    num_names = list(preprocessor.named_transformers_["num"].get_feature_names_out())
    feature_names = cat_names + num_names

    # Plots
    print("\n  Generating plots ...")
    plot_confusion_matrix(pipeline, X_test, y_test, threshold)
    plot_roc_curve(pipeline, X_test, y_test)
    plot_precision_recall_curve(pipeline, X_test, y_test)
    plot_calibration_curve(pipeline, X_test, y_test)
    plot_feature_importance(pipeline, feature_names)
    plot_lift_chart(pipeline, X_test, y_test)
    plot_shap_summary(pipeline, X_test)

    print("\n=== Evaluation complete ===")
    print(f"Plots saved to {FIGURES_DIR}/")
    return test_metrics


if __name__ == "__main__":
    full_evaluation()
