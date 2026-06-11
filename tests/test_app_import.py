"""Smoke tests for the Streamlit app module."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")


def _load_streamlit_app_module():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    spec = importlib.util.spec_from_file_location("hotel_streamlit_app", app_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_streamlit_app_imports_without_rendering():
    """Importing the app should expose helpers without executing main()."""
    module = _load_streamlit_app_module()
    assert hasattr(module, "main")
    assert hasattr(module, "build_booking_row")
    assert hasattr(module, "validate_booking_input")


def test_app_sample_booking_schema_is_valid():
    """Built-in sample bookings should match the model feature schema."""
    module = _load_streamlit_app_module()
    for sample in module.SAMPLE_BOOKINGS.values():
        row = module.build_booking_row(sample)
        assert module.validate_booking_input(row) == []
        assert list(row.columns) == module.ALL_FEATURES


def test_app_sample_batch_schema_is_valid():
    """Built-in batch template should validate against the model schema."""
    module = _load_streamlit_app_module()
    batch = module.build_sample_batch()

    assert module.validate_batch_input(batch) == []
    assert list(batch.columns) == module.ALL_FEATURES
    assert len(batch) == len(module.SAMPLE_BOOKINGS)


def test_batch_scoring_appends_prediction_and_value_columns():
    """Batch scoring should append probability, class, tier, and value fields."""
    module = _load_streamlit_app_module()

    class FakeModel:
        def predict_proba(self, frame):
            probabilities = np.linspace(0.20, 0.80, len(frame))
            return np.column_stack([1 - probabilities, probabilities])

    scored = module.score_batch(FakeModel(), module.build_sample_batch(), 0.31)

    expected_columns = {
        "cancellation_probability",
        "predicted_cancel",
        "risk_level",
        "booked_nights",
        "estimated_booking_value",
    }
    assert expected_columns.issubset(scored.columns)
    assert scored["cancellation_probability"].is_monotonic_decreasing
    assert set(scored["risk_level"]).issubset({"Low", "Medium", "High"})


def test_revenue_impact_simulator_targets_highest_risk_rows():
    """Revenue simulation should target the highest-probability bookings first."""
    module = _load_streamlit_app_module()
    scored = module.pd.DataFrame(
        {
            "cancellation_probability": [0.90, 0.20],
            "estimated_booking_value": [200.0, 500.0],
        }
    )

    impact = module.simulate_revenue_impact(
        scored,
        target_fraction=0.50,
        retention_rate=0.10,
        deposit_recovery_rate=0.00,
        contact_cost=5.0,
    )

    assert impact["targeted_bookings"] == 1
    assert impact["expected_cancellations"] == 0.90
    assert impact["expected_loss_at_risk"] == 180.0
    assert impact["retained_value"] == 18.0
    assert impact["outreach_cost"] == 5.0
    assert impact["net_value"] == 13.0
