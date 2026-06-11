"""Model training, validation-set selection, and artifact persistence.

Run as a module:
    python -m src.train

Or via Makefile:
    make train

Workflow
--------
1. Load and clean the dataset.
2. Perform a stratified 60 / 20 / 20 train / val / test split.
3. Fit candidate pipelines on the training set.
   - LogisticRegression and RandomForest: single-fit with fixed params.
   - DecisionTree: GridSearchCV over max_depth.
   - XGBoost: GridSearchCV over n_estimators, max_depth, learning_rate,
     subsample, and colsample_bytree (matches notebook Section 11).
4. Select the best model by F1 on the **validation set** (test set untouched).
5. Tune the final business threshold on validation data with ``5 * FN + 1 * FP``.
6. Save the winning pipeline to ``models/cancellation_model.joblib``.
7. Persist validation metrics and the cost-aware threshold to
   ``reports/metrics.json``.

The test set is evaluated separately in ``src/evaluation.py`` (``make evaluate``).
This separation ensures the reported test metrics are unbiased.
"""

from __future__ import annotations

import json
from datetime import date

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    print("  [warn] xgboost not installed - XGBClassifier skipped.")

from src.config import DATA_RAW, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from src.preprocessing import (
    _arrival_date_labels,
    _arrival_sort_key,
    build_pipeline,
    clean_data,
    load_data,
    split_data,
    split_data_time_based,
)

FALSE_NEGATIVE_COST = 5
FALSE_POSITIVE_COST = 1


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------

def _get_candidates(scale_pos_weight: float = 1.0) -> dict:
    """Return a dict of {name: unfitted sklearn estimator} to compare.

    XGBoost uses GridSearchCV internally so that ``make train`` produces the
    same optimally-tuned model as the notebook (Section 11).

    Parameters
    ----------
    scale_pos_weight : float
        Ratio of negative to positive training samples.  Passed to
        ``XGBClassifier`` to handle class imbalance.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    dt_base = DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    dt_param_grid = {
        "model__max_depth": [4, 6, 8],
        "model__min_samples_split": [20, 50, 100],
        "model__min_samples_leaf": [10, 30],
    }
    dt_pipe = build_pipeline(dt_base)

    candidates: dict = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "DecisionTree": GridSearchCV(
            dt_pipe,
            dt_param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            refit=True,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    if _XGB_AVAILABLE:
        _xgb_base = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        _xgb_param_grid = {
            "model__n_estimators":     [200, 300],
            "model__max_depth":        [4, 6],
            "model__learning_rate":    [0.05, 0.10],
            "model__subsample":        [0.8],
            "model__colsample_bytree": [0.8],
        }
        # Build the pipeline first so GridSearchCV can address params via
        # the "model__" prefix used in _xgb_param_grid.
        _xgb_pipe = build_pipeline(_xgb_base)
        candidates["XGBoost"] = GridSearchCV(
            _xgb_pipe,
            _xgb_param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=1,      # XGB itself uses n_jobs=-1; avoid nested parallelism
            refit=True,
            verbose=1,
        )

    return candidates


# ---------------------------------------------------------------------------
# Threshold optimisation
# ---------------------------------------------------------------------------

def _best_threshold_f1(pipeline, X_val, y_val) -> float:
    """Find the probability threshold on the validation set that maximises F1.

    Parameters
    ----------
    pipeline : fitted Pipeline
    X_val : pd.DataFrame
    y_val : pd.Series

    Returns
    -------
    float
        Optimal threshold in [0.1, 0.9].
    """
    probas = pipeline.predict_proba(X_val)[:, 1]
    return _best_threshold_f1_from_probas(probas, y_val)


def _best_threshold_f1_from_probas(probas, y_true) -> float:
    """Find the threshold that maximises F1 for already-computed probabilities."""
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.1, 0.91, 0.01):
        preds = (probas >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return round(float(best_t), 2)


def _cost_aware_threshold(pipeline, X_val, y_val) -> float:
    """Find the validation threshold that minimises the proxy business cost."""
    probas = pipeline.predict_proba(X_val)[:, 1]
    return _cost_aware_threshold_from_probas(
        probas,
        y_val,
        false_negative_cost=FALSE_NEGATIVE_COST,
        false_positive_cost=FALSE_POSITIVE_COST,
    )


def _cost_aware_threshold_from_probas(
    probas,
    y_true,
    false_negative_cost: int = FALSE_NEGATIVE_COST,
    false_positive_cost: int = FALSE_POSITIVE_COST,
) -> float:
    """Minimise ``false_negative_cost * FN + false_positive_cost * FP``."""
    y_true = np.asarray(y_true)
    best_cost, best_t = float("inf"), 0.5
    for t in np.linspace(0.05, 0.90, 86):
        preds = (probas >= t).astype(int)
        false_negatives = int(((preds == 0) & (y_true == 1)).sum())
        false_positives = int(((preds == 1) & (y_true == 0)).sum())
        cost = (
            false_negative_cost * false_negatives
            + false_positive_cost * false_positives
        )
        if cost < best_cost:
            best_cost, best_t = cost, t
    return round(float(best_t), 2)


def _threshold_metrics(probas, y_true, threshold: float, prefix: str) -> dict:
    """Return rounded classification metrics at a fixed threshold."""
    preds = (probas >= threshold).astype(int)
    return {
        f"{prefix}_f1": round(f1_score(y_true, preds, zero_division=0), 4),
        f"{prefix}_auc": round(roc_auc_score(y_true, probas), 4),
        f"{prefix}_pr_auc": round(average_precision_score(y_true, probas), 4),
        f"{prefix}_precision": round(
            precision_score(y_true, preds, zero_division=0), 4
        ),
        f"{prefix}_recall": round(recall_score(y_true, preds, zero_division=0), 4),
    }


def _scale_pos_weight(y_train) -> float:
    """Compute the negative/positive class ratio for XGBoost."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    return round(float(neg_count / pos_count), 2)


def _date_range_payload(X) -> dict:
    """Summarize the arrival-date range for a split."""
    sort_key = _arrival_sort_key(X)
    labels = _arrival_date_labels(X)
    return {
        "start": str(labels.loc[sort_key.idxmin()]),
        "end": str(labels.loc[sort_key.idxmax()]),
    }


def _time_based_sensitivity(best_pipe, best_name: str, df) -> dict:
    """Refit the selected model on earlier arrivals and test later arrivals."""
    (
        X_time_train,
        X_time_val,
        X_time_test,
        y_time_train,
        y_time_val,
        y_time_test,
    ) = split_data_time_based(df)

    temporal_pipe = clone(best_pipe)
    if "model__scale_pos_weight" in temporal_pipe.get_params():
        temporal_pipe.set_params(
            model__scale_pos_weight=_scale_pos_weight(y_time_train)
        )

    temporal_pipe.fit(X_time_train, y_time_train)

    f1_threshold = _best_threshold_f1(temporal_pipe, X_time_val, y_time_val)
    val_probas = temporal_pipe.predict_proba(X_time_val)[:, 1]
    val_metrics = _threshold_metrics(
        val_probas,
        y_time_val,
        f1_threshold,
        "val",
    )

    cost_threshold = _cost_aware_threshold(temporal_pipe, X_time_val, y_time_val)
    test_probas = temporal_pipe.predict_proba(X_time_test)[:, 1]
    test_metrics = _threshold_metrics(
        test_probas,
        y_time_test,
        cost_threshold,
        "test",
    )

    return {
        "split": "arrival_date chronological 60/20/20",
        "model": best_name,
        "policy": (
            "Same selected model and hyperparameters refit on earliest 60%, "
            "threshold tuned on next 20%, evaluated on latest 20%."
        ),
        "train_rows": len(X_time_train),
        "val_rows": len(X_time_val),
        "test_rows": len(X_time_test),
        "train_arrival_range": _date_range_payload(X_time_train),
        "val_arrival_range": _date_range_payload(X_time_val),
        "test_arrival_range": _date_range_payload(X_time_test),
        "f1_threshold": f1_threshold,
        "threshold": cost_threshold,
        **val_metrics,
        **test_metrics,
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(data_path=DATA_RAW) -> None:
    """End-to-end training pipeline.

    Loads data, splits it, compares candidates on the validation set,
    persists the best pipeline and its validation metrics.

    For XGBoost the candidate is a ``GridSearchCV`` wrapper; after fitting,
    ``best_estimator_`` (an already-fitted sklearn Pipeline) is extracted and
    used for threshold optimisation and downstream inference - consistent with
    the notebook workflow in Section 11.

    Parameters
    ----------
    data_path : Path or str
        Path to the raw CSV (default: ``DATA_RAW`` from config).
    """
    print("=== Hotel Booking Cancellation - Training Pipeline ===\n")

    # --- Data ---
    print("[1/4] Loading and cleaning data ...")
    df = load_data(data_path)
    df = clean_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # Compute scale_pos_weight for XGBoost (ratio of negatives to positives)
    spw = _scale_pos_weight(y_train)

    # --- Candidates ---
    print("\n[2/4] Training candidate models ...")
    # scale_pos_weight is baked into the XGBoost GridSearchCV at construction
    candidates = _get_candidates(scale_pos_weight=spw)

    results: dict = {}
    fitted_pipelines: dict = {}

    for name, estimator in candidates.items():
        print(f"  Fitting {name} ...", flush=True)

        # GridSearchCV (XGBoost) already wraps build_pipeline internally;
        # other estimators are plain sklearn estimators that need wrapping.
        if isinstance(estimator, GridSearchCV):
            estimator.fit(X_train, y_train)
            print(f"    Best params: {estimator.best_params_}")
            pipe = estimator.best_estimator_   # already a fitted Pipeline
        else:
            pipe = build_pipeline(estimator)
            pipe.fit(X_train, y_train)

        f1_threshold = _best_threshold_f1(pipe, X_val, y_val)
        val_probas = pipe.predict_proba(X_val)[:, 1]
        metrics = {
            **_threshold_metrics(val_probas, y_val, f1_threshold, "val"),
            "f1_threshold": f1_threshold,
        }
        results[name] = metrics
        fitted_pipelines[name] = pipe
        print(
            f"    val F1={metrics['val_f1']:.4f}  "
            f"AUC={metrics['val_auc']:.4f}  "
            f"PR-AUC={metrics['val_pr_auc']:.4f}  "
            f"F1 threshold={f1_threshold}"
        )

    # --- Model selection ---
    print("\n[3/4] Selecting best model by validation F1 ...")
    best_name = max(results, key=lambda n: results[n]["val_f1"])
    best_pipe = fitted_pipelines[best_name]
    best_metrics = results[best_name]
    cost_threshold = _cost_aware_threshold(best_pipe, X_val, y_val)
    print(f"  Winner: {best_name}  (val F1={best_metrics['val_f1']:.4f})")
    print(
        "  Cost-aware threshold: "
        f"{cost_threshold:.2f} "
        f"({FALSE_NEGATIVE_COST} * FN + {FALSE_POSITIVE_COST} * FP on validation)"
    )
    print("  NOTE: test set has NOT been evaluated - run `make evaluate` separately.")

    print("\n[3b/4] Running time-based sensitivity check ...")
    time_based_sensitivity = _time_based_sensitivity(best_pipe, best_name, df)
    print(
        "  Time-based test metrics: "
        f"F1={time_based_sensitivity['test_f1']:.4f}  "
        f"AUC={time_based_sensitivity['test_auc']:.4f}  "
        f"PR-AUC={time_based_sensitivity['test_pr_auc']:.4f}"
    )

    # --- Persist ---
    print("\n[4/4] Saving artifacts ...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"  Model  -> {MODEL_PATH}")

    # Capture XGBoost best params if available (strip "model__" prefix)
    xgb_best_params: dict | None = None
    if best_name == "XGBoost" and "XGBoost" in candidates:
        cv_obj = candidates["XGBoost"]
        if isinstance(cv_obj, GridSearchCV):
            xgb_best_params = {
                k.replace("model__", ""): v
                for k, v in cv_obj.best_params_.items()
            }

    output = {
        "model": best_name,
        "threshold": cost_threshold,
        "threshold_policy": (
            "Validation-set proxy cost optimization: "
            f"{FALSE_NEGATIVE_COST} * FN + {FALSE_POSITIVE_COST} * FP"
        ),
        "f1_threshold": best_metrics["f1_threshold"],
        "val_f1": best_metrics["val_f1"],
        "val_auc": best_metrics["val_auc"],
        "val_pr_auc": best_metrics["val_pr_auc"],
        "val_precision": best_metrics["val_precision"],
        "val_recall": best_metrics["val_recall"],
        "xgb_best_params": xgb_best_params,
        "test_f1": None,       # filled by make evaluate
        "test_auc": None,
        "test_pr_auc": None,
        "test_precision": None,
        "test_recall": None,
        "time_based_sensitivity": time_based_sensitivity,
        "all_candidates": results,
        "train_date": str(date.today()),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as fh:
        json.dump(output, fh, indent=2)
    print(f"  Metrics -> {METRICS_PATH}")

    print("\n=== Training complete ===")
    print("Next step: run `make evaluate` to compute unbiased test-set metrics.")


if __name__ == "__main__":
    train()
