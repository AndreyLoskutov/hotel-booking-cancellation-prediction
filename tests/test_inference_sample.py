"""Inference smoke test using one valid booking sample."""

import pytest

from src.config import ALL_FEATURES, MODEL_PATH
from src.predict import get_risk_level, load_model, predict_class, predict_proba


def _sample_booking_frame():
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(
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


def test_valid_sample_booking_generates_prediction():
    """A valid single booking should produce probability, class, and risk tier."""
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    if not MODEL_PATH.exists():
        pytest.skip(f"Model artifact not found at {MODEL_PATH}")

    model = load_model(MODEL_PATH)
    row = _sample_booking_frame()

    probability = predict_proba(model, row)
    prediction = predict_class(model, row, threshold=0.31)
    risk = get_risk_level(probability)

    assert isinstance(probability, float)
    assert 0.0 <= probability <= 1.0
    assert prediction in {0, 1}
    assert risk in {"Low", "Medium", "High"}
