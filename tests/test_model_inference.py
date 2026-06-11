"""Smoke test for the saved model artifact."""

import pytest

from src.config import ALL_FEATURES, MODEL_PATH
from src.predict import get_risk_level, load_model, predict_proba


def test_saved_model_scores_sample_booking():
    """The committed/local model artifact should load and score one booking."""
    pd = pytest.importorskip("pandas")
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    if not MODEL_PATH.exists():
        pytest.skip(f"Model artifact not found at {MODEL_PATH}")

    model = load_model(MODEL_PATH)
    row = pd.DataFrame(
        [
            {
                "type_of_meal_plan": "Meal Plan 1",
                "room_type_reserved": "Room_Type 1",
                "market_segment_type": "Online",
                "no_of_adults": 2,
                "no_of_children": 0,
                "no_of_weekend_nights": 1,
                "no_of_week_nights": 2,
                "required_car_parking_space": 0,
                "lead_time": 45,
                "arrival_year": 2018,
                "arrival_month": 7,
                "arrival_date": 15,
                "repeated_guest": 0,
                "no_of_previous_cancellations": 0,
                "no_of_previous_bookings_not_canceled": 0,
                "avg_price_per_room": 120.0,
                "no_of_special_requests": 1,
            }
        ],
        columns=ALL_FEATURES,
    )

    probability = predict_proba(model, row)
    assert 0.0 <= probability <= 1.0
    assert get_risk_level(probability) in {"Low", "Medium", "High"}
