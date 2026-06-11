"""Smoke tests for the Streamlit app's core prediction logic.

We do NOT test Streamlit UI rendering in CI (no browser / display server).
Instead, we test the exact prediction function the app calls so we know
the data path from user input → model output is intact.
"""

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.predict import get_risk_level, load_model, predict_proba
from src.preprocessing import build_pipeline, split_data


@pytest.fixture
def app_style_input():
    """Synthetic input row matching what the Streamlit app constructs."""
    return pd.DataFrame(
        [
            {
                "no_of_adults": 2,
                "no_of_children": 0,
                "no_of_weekend_nights": 1,
                "no_of_week_nights": 3,
                "type_of_meal_plan": "Meal Plan 1",
                "required_car_parking_space": 0,
                "room_type_reserved": "Room_Type 1",
                "lead_time": 90,
                "arrival_year": 2018,
                "arrival_month": 7,
                "arrival_date": 15,
                "market_segment_type": "Online",
                "repeated_guest": 0,
                "no_of_previous_cancellations": 0,
                "no_of_previous_bookings_not_canceled": 0,
                "avg_price_per_room": 120.0,
                "no_of_special_requests": 1,
            }
        ]
    )


def test_app_prediction_pipeline_smoke(sample_df, app_style_input, tmp_path):
    """End-to-end: train mini model → predict on app-style input → get risk level."""
    # Train a minimal pipeline
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    # Save and reload (mimics what the app does)
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)
    loaded = load_model(model_path)

    # Predict
    proba = predict_proba(loaded, app_style_input)
    risk = get_risk_level(proba)

    assert 0.0 <= proba <= 1.0, f"Probability out of range: {proba}"
    assert risk in ("Low", "Medium", "High"), f"Unexpected risk level: {risk}"


def test_app_handles_missing_model_gracefully(tmp_path):
    """The app's load_model call must raise FileNotFoundError, not crash silently."""
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
