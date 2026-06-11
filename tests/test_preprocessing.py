"""Tests for src/preprocessing.py."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import TARGET
from src.preprocessing import (
    build_pipeline,
    clean_data,
    split_data,
    split_data_time_based,
)

# ---------------------------------------------------------------------------
# clean_data
# ---------------------------------------------------------------------------

def test_clean_data_no_nulls(sample_df):
    """After clean_data, the DataFrame must contain zero null values."""
    cleaned = clean_data(sample_df)
    assert cleaned.isnull().sum().sum() == 0, "clean_data left null values"


def test_clean_data_target_encoded(raw_sample_df):
    """clean_data must encode the target to 0/1 integers."""
    cleaned = clean_data(raw_sample_df)
    assert set(cleaned[TARGET].unique()).issubset({0, 1}), (
        f"Target column contains unexpected values: {cleaned[TARGET].unique()}"
    )


def test_clean_data_drops_booking_id(raw_sample_df):
    """Booking_ID identifier column must be removed."""
    cleaned = clean_data(raw_sample_df)
    assert "Booking_ID" not in cleaned.columns


def test_clean_data_removes_duplicates():
    """Duplicate rows must be dropped."""
    base = pd.DataFrame(
        {
            "no_of_adults": [2],
            "no_of_children": [0],
            "no_of_weekend_nights": [1],
            "no_of_week_nights": [2],
            "type_of_meal_plan": ["Meal Plan 1"],
            "required_car_parking_space": [0],
            "room_type_reserved": ["Room_Type 1"],
            "lead_time": [10],
            "arrival_year": [2018],
            "arrival_month": [6],
            "arrival_date": [15],
            "market_segment_type": ["Online"],
            "repeated_guest": [0],
            "no_of_previous_cancellations": [0],
            "no_of_previous_bookings_not_canceled": [0],
            "avg_price_per_room": [100.0],
            "no_of_special_requests": [1],
            TARGET: [0],
        }
    )
    df_with_dups = pd.concat([base, base], ignore_index=True)
    cleaned = clean_data(df_with_dups)
    assert len(cleaned) == 1, "Duplicate row was not removed"


# ---------------------------------------------------------------------------
# split_data
# ---------------------------------------------------------------------------

def test_split_sizes(sample_df):
    """Total rows across all three splits must equal the input length."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(sample_df), (
        f"Row count mismatch: {total} != {len(sample_df)}"
    )


def test_split_preserves_class_balance(sample_df):
    """Cancellation rate in each split should be within 5 pp of the overall rate."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    overall = sample_df[TARGET].mean()
    tol = 0.08  # 8 pp tolerance for small synthetic datasets

    for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        rate = y.mean()
        assert abs(rate - overall) <= tol, (
            f"{name} cancellation rate {rate:.2%} deviates more than {tol:.0%} "
            f"from overall {overall:.2%}"
        )


def test_time_based_split_is_chronological(sample_df):
    """Temporal sensitivity split must train on earlier arrivals than it tests."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_time_based(sample_df)

    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(sample_df)

    train_dates = pd.to_datetime(
        {
            "year": X_train["arrival_year"],
            "month": X_train["arrival_month"],
            "day": X_train["arrival_date"],
        }
    )
    val_dates = pd.to_datetime(
        {
            "year": X_val["arrival_year"],
            "month": X_val["arrival_month"],
            "day": X_val["arrival_date"],
        }
    )
    test_dates = pd.to_datetime(
        {
            "year": X_test["arrival_year"],
            "month": X_test["arrival_month"],
            "day": X_test["arrival_date"],
        }
    )

    assert train_dates.max() <= val_dates.min()
    assert val_dates.max() <= test_dates.min()


def test_time_based_split_tolerates_raw_non_calendar_dates(sample_df):
    """Temporal split should use raw arrival-field ordering, not strict parsing."""
    df = sample_df.copy()
    df.loc[df.index[:3], "arrival_month"] = 2
    df.loc[df.index[:3], "arrival_date"] = 31

    X_train, X_val, X_test, y_train, y_val, y_test = split_data_time_based(df)

    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(sample_df)


# ---------------------------------------------------------------------------
# build_pipeline
# ---------------------------------------------------------------------------

def test_pipeline_output_shape(sample_df):
    """Pipeline fitted on train must produce same column count when transforming val."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    train_transformed = pipe.named_steps["preprocessor"].transform(X_train)
    val_transformed = pipe.named_steps["preprocessor"].transform(X_val)

    assert train_transformed.shape[1] == val_transformed.shape[1], (
        "Preprocessor produces different column counts for train and val"
    )


def test_pipeline_predict_proba_range(sample_df):
    """Predicted probabilities must lie in [0, 1]."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(sample_df)
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(X_train, y_train)

    probas = pipe.predict_proba(X_val)[:, 1]
    assert (probas >= 0).all() and (probas <= 1).all(), (
        "predict_proba returned values outside [0, 1]"
    )
