"""Tests for the saved model artifact contract."""

import pytest

from src.config import MODEL_PATH
from src.predict import load_model


def test_model_artifact_exists():
    """The Streamlit app and Docker image require a saved model artifact."""
    assert MODEL_PATH.exists(), f"Expected model artifact at {MODEL_PATH}"


def test_model_artifact_loads_and_exposes_inference_interface():
    """The saved artifact must load and provide sklearn-style inference methods."""
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    model = load_model(MODEL_PATH)

    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert callable(model.predict)
    assert callable(model.predict_proba)
