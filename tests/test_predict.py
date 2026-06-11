"""Tests for src/predict.py."""

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from src.predict import get_risk_level, load_model, predict_class, predict_proba
from src.preprocessing import build_pipeline, split_data

# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------

def test_load_model_missing_raises(tmp_path):
    """load_model must raise FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError, match="make train"):
        load_model(tmp_path / "nonexistent_model.joblib")


def test_load_model_returns_pipeline(tmp_path, sample_df):
    """load_model must return the same pipeline object that was saved."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(pipe, model_path)

    loaded = load_model(model_path)
    assert hasattr(loaded, "predict_proba"), "Loaded object is not a valid pipeline"


# ---------------------------------------------------------------------------
# predict_proba
# ---------------------------------------------------------------------------

def test_predict_proba_range(sample_df):
    """predict_proba must return a float in [0, 1]."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    single_row = X_val.iloc[[0]]
    proba = predict_proba(pipe, single_row)

    assert isinstance(proba, float), f"Expected float, got {type(proba)}"
    assert 0.0 <= proba <= 1.0, f"Probability out of range: {proba}"


# ---------------------------------------------------------------------------
# predict_class
# ---------------------------------------------------------------------------

def test_predict_class_binary(sample_df):
    """predict_class must return 0 or 1."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    single_row = X_val.iloc[[0]]
    cls = predict_class(pipe, single_row, threshold=0.5)

    assert cls in (0, 1), f"predict_class returned unexpected value: {cls}"


def test_predict_class_threshold_high(sample_df):
    """With threshold=1.0, all predictions should be 0 (not canceled)."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    for i in range(min(5, len(X_val))):
        cls = predict_class(pipe, X_val.iloc[[i]], threshold=1.0)
        assert cls == 0, f"With threshold=1.0 expected 0, got {cls}"


# ---------------------------------------------------------------------------
# get_risk_level
# ---------------------------------------------------------------------------

def test_risk_level_low():
    assert get_risk_level(0.10) == "Low"
    assert get_risk_level(0.34) == "Low"


def test_risk_level_medium():
    assert get_risk_level(0.35) == "Medium"
    assert get_risk_level(0.50) == "Medium"
    assert get_risk_level(0.64) == "Medium"


def test_risk_level_high():
    assert get_risk_level(0.65) == "High"
    assert get_risk_level(0.99) == "High"


def test_risk_level_boundary_values():
    """Boundary values must map correctly (≥0.65 → High, <0.35 → Low)."""
    assert get_risk_level(0.649) == "Medium"
    assert get_risk_level(0.650) == "High"
    assert get_risk_level(0.349) == "Low"
    assert get_risk_level(0.350) == "Medium"
