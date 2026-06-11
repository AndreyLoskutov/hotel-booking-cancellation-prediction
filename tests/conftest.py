"""Shared pytest fixtures for the test suite."""

import numpy as np
import pandas as pd
import pytest

from src.config import TARGET

# ---------------------------------------------------------------------------
# Minimal synthetic dataset
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a small synthetic DataFrame that matches the real schema.

    Uses 200 rows so stratified splitting works without errors.
    The target column is already encoded as 0/1 (as returned by clean_data).
    """
    rng = np.random.default_rng(42)
    n = 200

    df = pd.DataFrame(
        {
            "no_of_adults": rng.integers(1, 4, n),
            "no_of_children": rng.integers(0, 3, n),
            "no_of_weekend_nights": rng.integers(0, 5, n),
            "no_of_week_nights": rng.integers(1, 10, n),
            "type_of_meal_plan": rng.choice(
                ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"], n
            ),
            "required_car_parking_space": rng.integers(0, 2, n),
            "room_type_reserved": rng.choice(
                ["Room_Type 1", "Room_Type 2", "Room_Type 3"], n
            ),
            "lead_time": rng.integers(0, 365, n),
            "arrival_year": rng.choice([2017, 2018], n),
            "arrival_month": rng.integers(1, 13, n),
            "arrival_date": rng.integers(1, 29, n),
            "market_segment_type": rng.choice(
                ["Online", "Offline", "Corporate", "Aviation", "Complementary"], n
            ),
            "repeated_guest": rng.integers(0, 2, n),
            "no_of_previous_cancellations": rng.integers(0, 5, n),
            "no_of_previous_bookings_not_canceled": rng.integers(0, 10, n),
            "avg_price_per_room": rng.uniform(50, 300, n).round(2),
            "no_of_special_requests": rng.integers(0, 5, n),
            TARGET: rng.integers(0, 2, n),  # already encoded
        }
    )
    return df


@pytest.fixture
def raw_sample_df(sample_df) -> pd.DataFrame:
    """Like sample_df but with string target values (pre-clean_data state)."""
    df = sample_df.copy()
    df[TARGET] = df[TARGET].map({1: "Canceled", 0: "Not_Canceled"})
    df.insert(0, "Booking_ID", [f"INN{i:05d}" for i in range(len(df))])
    return df
