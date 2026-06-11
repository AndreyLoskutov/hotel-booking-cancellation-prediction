"""Streamlit app for hotel booking cancellation risk scoring.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure `src` is importable when Streamlit launches from another directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CLEAN_ROWS,
    DATA_PERIOD,
    DEFAULT_DECISION_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    METRICS_PATH,
    MODEL_DISPLAY_NAME,
    MODEL_PATH,
    NUMERIC_FEATURES,
)
from src.predict import get_risk_level, load_model, predict_proba  # noqa: E402

DEFAULT_BOOKING: dict[str, Any] = {
    "lead_time": 30,
    "market_segment_type": "Online",
    "no_of_special_requests": 0,
    "avg_price_per_room": 100.0,
    "type_of_meal_plan": "Meal Plan 1",
    "no_of_adults": 2,
    "no_of_children": 0,
    "no_of_weekend_nights": 1,
    "no_of_week_nights": 2,
    "room_type_reserved": "Room_Type 1",
    "repeated_guest": False,
    "no_of_previous_cancellations": 0,
    "no_of_previous_bookings_not_canceled": 0,
    "required_car_parking_space": False,
    "arrival_month": 6,
    "arrival_date": 15,
    "arrival_year": 2018,
}

SAMPLE_BOOKINGS: dict[str, dict[str, Any]] = {
    "Custom/default booking": DEFAULT_BOOKING,
    "High-risk advance online booking": {
        **DEFAULT_BOOKING,
        "lead_time": 120,
        "market_segment_type": "Online",
        "no_of_special_requests": 0,
        "avg_price_per_room": 145.0,
        "no_of_week_nights": 4,
    },
    "Lower-risk returning guest": {
        **DEFAULT_BOOKING,
        "lead_time": 7,
        "market_segment_type": "Corporate",
        "no_of_special_requests": 2,
        "repeated_guest": True,
        "no_of_previous_bookings_not_canceled": 5,
        "required_car_parking_space": True,
    },
}

INPUT_RANGES: dict[str, tuple[float, float]] = {
    "lead_time": (0, 500),
    "arrival_year": (2017, 2018),
    "arrival_month": (1, 12),
    "arrival_date": (1, 31),
    "avg_price_per_room": (0, 600),
    "no_of_special_requests": (0, 5),
    "no_of_previous_cancellations": (0, 10),
    "no_of_previous_bookings_not_canceled": (0, 50),
}


@st.cache_resource
def load_cached_model():
    """Load the fitted sklearn pipeline once per Streamlit session."""
    return load_model(MODEL_PATH)


def load_metrics() -> tuple[float, str]:
    """Return saved decision threshold and model name."""
    if not METRICS_PATH.exists():
        return DEFAULT_DECISION_THRESHOLD, MODEL_DISPLAY_NAME

    with open(METRICS_PATH, encoding="utf-8") as fh:
        metrics = json.load(fh)

    threshold = float(metrics.get("threshold", DEFAULT_DECISION_THRESHOLD))
    model_name = str(metrics.get("model", MODEL_DISPLAY_NAME))
    return threshold, model_name


def build_booking_row(values: dict[str, Any]) -> pd.DataFrame:
    """Build a single-row model input frame in training feature order."""
    row = {
        "no_of_adults": int(values["no_of_adults"]),
        "no_of_children": int(values["no_of_children"]),
        "no_of_weekend_nights": int(values["no_of_weekend_nights"]),
        "no_of_week_nights": int(values["no_of_week_nights"]),
        "type_of_meal_plan": str(values["type_of_meal_plan"]),
        "required_car_parking_space": int(values["required_car_parking_space"]),
        "room_type_reserved": str(values["room_type_reserved"]),
        "lead_time": int(values["lead_time"]),
        "arrival_year": int(values["arrival_year"]),
        "arrival_month": int(values["arrival_month"]),
        "arrival_date": int(values["arrival_date"]),
        "market_segment_type": str(values["market_segment_type"]),
        "repeated_guest": int(values["repeated_guest"]),
        "no_of_previous_cancellations": int(values["no_of_previous_cancellations"]),
        "no_of_previous_bookings_not_canceled": int(
            values["no_of_previous_bookings_not_canceled"]
        ),
        "avg_price_per_room": float(values["avg_price_per_room"]),
        "no_of_special_requests": int(values["no_of_special_requests"]),
    }
    return pd.DataFrame([row], columns=ALL_FEATURES)


def validate_booking_input(row: pd.DataFrame) -> list[str]:
    """Validate model input before inference."""
    errors: list[str] = []

    missing = [col for col in ALL_FEATURES if col not in row.columns]
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
        return errors

    if len(row) != 1:
        errors.append("Expected exactly one booking row.")

    for col, (lower, upper) in INPUT_RANGES.items():
        value = float(row.iloc[0][col])
        if value < lower or value > upper:
            errors.append(f"{col} must be between {lower} and {upper}.")

    total_nights = int(row.iloc[0]["no_of_weekend_nights"]) + int(
        row.iloc[0]["no_of_week_nights"]
    )
    if total_nights <= 0:
        errors.append("Booking must include at least one night.")

    return errors


def build_sample_batch() -> pd.DataFrame:
    """Return built-in sample bookings in model feature order."""
    rows = [build_booking_row(values) for values in SAMPLE_BOOKINGS.values()]
    return pd.concat(rows, ignore_index=True)


def prepare_batch_input(batch_df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a batch input frame to the model feature schema."""
    frame = batch_df[ALL_FEATURES].copy()

    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="raise")

    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype(str)

    return frame


def validate_batch_input(batch_df: pd.DataFrame) -> list[str]:
    """Validate a batch scoring CSV before inference."""
    errors: list[str] = []

    if batch_df.empty:
        errors.append("Batch file contains no rows.")
        return errors

    missing = [col for col in ALL_FEATURES if col not in batch_df.columns]
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
        return errors

    try:
        frame = prepare_batch_input(batch_df)
    except Exception as exc:
        errors.append(f"Could not coerce batch columns to model schema: {exc}")
        return errors

    for col, (lower, upper) in INPUT_RANGES.items():
        invalid = (frame[col] < lower) | (frame[col] > upper)
        if invalid.any():
            errors.append(
                f"{col} has {int(invalid.sum())} row(s) outside "
                f"{lower}-{upper}."
            )

    total_nights = frame["no_of_weekend_nights"] + frame["no_of_week_nights"]
    if (total_nights <= 0).any():
        errors.append("Every booking must include at least one night.")

    return errors


def score_batch(model, batch_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score a batch of bookings and append prediction columns."""
    frame = prepare_batch_input(batch_df)
    probabilities = model.predict_proba(frame)[:, 1]

    scored = frame.copy()
    scored["cancellation_probability"] = probabilities
    scored["predicted_cancel"] = probabilities >= threshold
    scored["risk_level"] = [get_risk_level(float(p)) for p in probabilities]
    scored["booked_nights"] = (
        scored["no_of_weekend_nights"] + scored["no_of_week_nights"]
    )
    scored["estimated_booking_value"] = (
        scored["avg_price_per_room"] * scored["booked_nights"]
    )
    return scored.sort_values("cancellation_probability", ascending=False)


def simulate_revenue_impact(
    scored_df: pd.DataFrame,
    target_fraction: float,
    retention_rate: float,
    deposit_recovery_rate: float,
    contact_cost: float,
) -> dict[str, float]:
    """Estimate campaign value for the top-risk share of scored bookings."""
    if scored_df.empty:
        raise ValueError("Revenue simulation requires at least one scored booking.")

    required = {"cancellation_probability", "estimated_booking_value"}
    missing = required.difference(scored_df.columns)
    if missing:
        raise ValueError(f"Scored data is missing required columns: {sorted(missing)}")

    n_target = max(1, int(round(len(scored_df) * target_fraction)))
    targeted = scored_df.sort_values(
        "cancellation_probability", ascending=False
    ).head(n_target)

    expected_cancellations = float(targeted["cancellation_probability"].sum())
    expected_loss_at_risk = float(
        (
            targeted["cancellation_probability"]
            * targeted["estimated_booking_value"]
        ).sum()
    )
    retained_value = expected_loss_at_risk * retention_rate
    deposit_recovery_value = (
        expected_loss_at_risk * (1 - retention_rate) * deposit_recovery_rate
    )
    outreach_cost = n_target * contact_cost
    gross_value = retained_value + deposit_recovery_value
    net_value = gross_value - outreach_cost

    return {
        "targeted_bookings": float(n_target),
        "expected_cancellations": expected_cancellations,
        "expected_loss_at_risk": expected_loss_at_risk,
        "retained_value": retained_value,
        "deposit_recovery_value": deposit_recovery_value,
        "outreach_cost": outreach_cost,
        "gross_value": gross_value,
        "net_value": net_value,
    }


def render_recommendation(risk: str, threshold: float) -> None:
    """Render business-language guidance for a risk tier."""
    if risk == "High":
        st.error(
            "**HIGH RISK**\n\n"
            "Recommended action: offer a non-refundable rate or require a larger "
            "deposit where the customer policy allows it.\n\n"
            "Business interpretation: this booking is in the highest risk tier, "
            "so missed-cancellation cost may outweigh added guest friction."
        )
    elif risk == "Medium":
        st.warning(
            "**MEDIUM RISK**\n\n"
            "Recommended action: send confirmation outreach or request a partial "
            "deposit.\n\n"
            "Business interpretation: the booking has a meaningful cancellation "
            "signal, but the decision should balance revenue risk and guest "
            "experience."
        )
    else:
        st.success(
            "**LOW RISK**\n\n"
            "Recommended action: keep standard flexible booking terms.\n\n"
            "Business interpretation: avoid unnecessary friction for lower-risk "
            "bookings."
        )

    st.caption(
        f"Model decision threshold: {threshold:.2f}. "
        "Predictions are probabilistic estimates, not guarantees."
    )


def render_single_prediction_tab(model, threshold: float) -> None:
    """Render one-booking prediction controls and result."""
    st.subheader("Single Booking Prediction")
    sample_name = st.selectbox("Sample booking", list(SAMPLE_BOOKINGS))
    defaults = SAMPLE_BOOKINGS[sample_name]

    col1, col2 = st.columns(2)

    with col1:
        lead_time = st.slider(
            "Lead time (days before arrival)",
            0,
            500,
            int(defaults["lead_time"]),
        )
        market_options = ["Online", "Offline", "Corporate", "Aviation", "Complementary"]
        market_segment_type = st.selectbox(
            "Market segment",
            market_options,
            index=market_options.index(str(defaults["market_segment_type"])),
        )
        no_of_special_requests = st.slider(
            "Number of special requests",
            0,
            5,
            int(defaults["no_of_special_requests"]),
        )
        avg_price_per_room = st.number_input(
            "Average price per room",
            0.0,
            600.0,
            float(defaults["avg_price_per_room"]),
            step=5.0,
        )
        meal_options = ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"]
        type_of_meal_plan = st.selectbox(
            "Meal plan",
            meal_options,
            index=meal_options.index(str(defaults["type_of_meal_plan"])),
        )

    with col2:
        no_of_adults = st.slider(
            "Number of adults",
            1,
            4,
            int(defaults["no_of_adults"]),
        )
        no_of_children = st.slider(
            "Number of children",
            0,
            4,
            int(defaults["no_of_children"]),
        )
        no_of_weekend_nights = st.slider(
            "Weekend nights",
            0,
            7,
            int(defaults["no_of_weekend_nights"]),
        )
        no_of_week_nights = st.slider(
            "Weekday nights",
            0,
            14,
            int(defaults["no_of_week_nights"]),
        )
        room_options = [
            "Room_Type 1",
            "Room_Type 2",
            "Room_Type 3",
            "Room_Type 4",
            "Room_Type 5",
            "Room_Type 6",
            "Room_Type 7",
        ]
        room_type_reserved = st.selectbox(
            "Room type",
            room_options,
            index=room_options.index(str(defaults["room_type_reserved"])),
        )

    with st.expander("Guest history and arrival timing"):
        repeated_guest = st.checkbox(
            "Returning guest",
            value=bool(defaults["repeated_guest"]),
        )
        no_of_previous_cancellations = st.slider(
            "Previous cancellations",
            0,
            10,
            int(defaults["no_of_previous_cancellations"]),
        )
        no_of_previous_bookings_not_canceled = st.slider(
            "Previous non-cancelled bookings",
            0,
            50,
            int(defaults["no_of_previous_bookings_not_canceled"]),
        )
        required_car_parking_space = st.checkbox(
            "Car parking requested",
            value=bool(defaults["required_car_parking_space"]),
        )
        arrival_month = st.slider(
            "Arrival month",
            1,
            12,
            int(defaults["arrival_month"]),
        )
        arrival_date = st.slider(
            "Arrival day of month",
            1,
            31,
            int(defaults["arrival_date"]),
        )
        year_options = [2017, 2018]
        arrival_year = st.selectbox(
            "Arrival year",
            year_options,
            index=year_options.index(int(defaults["arrival_year"])),
            help=(
                f"The model was trained on {DATA_PERIOD} INN Hotels data. "
                "Year should be interpreted as a historical seasonality signal."
            ),
        )

    values = {
        "lead_time": lead_time,
        "market_segment_type": market_segment_type,
        "no_of_special_requests": no_of_special_requests,
        "avg_price_per_room": avg_price_per_room,
        "type_of_meal_plan": type_of_meal_plan,
        "no_of_adults": no_of_adults,
        "no_of_children": no_of_children,
        "no_of_weekend_nights": no_of_weekend_nights,
        "no_of_week_nights": no_of_week_nights,
        "room_type_reserved": room_type_reserved,
        "repeated_guest": repeated_guest,
        "no_of_previous_cancellations": no_of_previous_cancellations,
        "no_of_previous_bookings_not_canceled": no_of_previous_bookings_not_canceled,
        "required_car_parking_space": required_car_parking_space,
        "arrival_month": arrival_month,
        "arrival_date": arrival_date,
        "arrival_year": arrival_year,
    }

    if st.button("Estimate cancellation risk", type="primary"):
        row = build_booking_row(values)
        errors = validate_booking_input(row)
        if errors:
            st.error(
                "Input validation failed:\n\n"
                + "\n".join(f"- {err}" for err in errors)
            )
            st.stop()

        proba = predict_proba(model, row)
        risk = get_risk_level(proba)

        st.divider()
        st.metric("Cancellation probability", f"{proba:.0%}")
        st.caption(
            f"Risk tiers: Low < {LOW_RISK_THRESHOLD:.0%}; "
            f"Medium {LOW_RISK_THRESHOLD:.0%}-{HIGH_RISK_THRESHOLD:.0%}; "
            f"High >= {HIGH_RISK_THRESHOLD:.0%}."
        )
        render_recommendation(risk, threshold)


def render_batch_scoring_tab(model, threshold: float) -> None:
    """Render CSV batch scoring controls and outputs."""
    st.subheader("Batch Scoring")
    sample_batch = build_sample_batch()
    st.download_button(
        "Download CSV template",
        sample_batch.to_csv(index=False).encode("utf-8"),
        file_name="hotel_batch_scoring_template.csv",
        mime="text/csv",
    )

    uploaded_batch = st.file_uploader("Batch booking CSV", type=["csv"])
    use_sample_batch = st.checkbox("Use sample batch", value=uploaded_batch is None)
    batch_df: pd.DataFrame | None = None

    if uploaded_batch is not None:
        batch_df = pd.read_csv(uploaded_batch)
    elif use_sample_batch:
        batch_df = sample_batch

    if batch_df is not None:
        batch_errors = validate_batch_input(batch_df)
        if batch_errors:
            st.error(
                "Batch validation failed:\n\n"
                + "\n".join(f"- {err}" for err in batch_errors)
            )
        else:
            scored_batch = score_batch(model, batch_df, threshold)
            st.session_state["last_scored_batch"] = scored_batch

            high_risk_count = int((scored_batch["risk_level"] == "High").sum())
            expected_cancellations = scored_batch[
                "cancellation_probability"
            ].sum()

            b1, b2, b3 = st.columns(3)
            b1.metric("Bookings scored", f"{len(scored_batch):,}")
            b2.metric("High-risk bookings", f"{high_risk_count:,}")
            b3.metric("Expected cancellations", f"{expected_cancellations:.1f}")

            preview = scored_batch.copy()
            preview["cancellation_probability"] = preview[
                "cancellation_probability"
            ].map("{:.1%}".format)
            preview["estimated_booking_value"] = preview[
                "estimated_booking_value"
            ].map("${:,.0f}".format)
            st.dataframe(preview, use_container_width=True, hide_index=True)
            st.download_button(
                "Download scored CSV",
                scored_batch.to_csv(index=False).encode("utf-8"),
                file_name="hotel_cancellation_predictions.csv",
                mime="text/csv",
            )


def render_roi_simulator_tab(model, threshold: float) -> None:
    """Render ROI simulator controls and outputs."""
    st.subheader("ROI Simulator")
    scored_for_sim = st.session_state.get("last_scored_batch")
    if scored_for_sim is None:
        sample_batch = build_sample_batch()
        scored_for_sim = score_batch(model, sample_batch, threshold)

    s1, s2 = st.columns(2)
    with s1:
        target_pct = st.slider(
            "Top risk share to target (%)",
            5,
            50,
            30,
            step=5,
        )
        retention_pct = st.slider(
            "Cancellation save rate (%)",
            0,
            100,
            15,
            step=1,
        )
    with s2:
        deposit_recovery_pct = st.slider(
            "Deposit recovery rate (%)",
            0,
            100,
            0,
            step=5,
        )
        contact_cost = st.number_input(
            "Outreach cost per booking",
            0.0,
            100.0,
            5.0,
            step=1.0,
        )

    impact = simulate_revenue_impact(
        scored_for_sim,
        target_fraction=target_pct / 100,
        retention_rate=retention_pct / 100,
        deposit_recovery_rate=deposit_recovery_pct / 100,
        contact_cost=contact_cost,
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Targeted bookings", f"{impact['targeted_bookings']:,.0f}")
    r2.metric("Expected cancellations", f"{impact['expected_cancellations']:.1f}")
    r3.metric("Revenue at risk", f"${impact['expected_loss_at_risk']:,.0f}")
    r4.metric("Net value", f"${impact['net_value']:,.0f}")

    scenario_rows = []
    for pct in [i / 100 for i in range(5, 55, 5)]:
        row = simulate_revenue_impact(
            scored_for_sim,
            target_fraction=pct,
            retention_rate=retention_pct / 100,
            deposit_recovery_rate=deposit_recovery_pct / 100,
            contact_cost=contact_cost,
        )
        scenario_rows.append(
            {
                "Targeted share": f"{pct:.0%}",
                "Bookings": int(row["targeted_bookings"]),
                "Expected cancellations": round(row["expected_cancellations"], 1),
                "Revenue at risk": round(row["expected_loss_at_risk"]),
                "Gross value": round(row["gross_value"]),
                "Outreach cost": round(row["outreach_cost"]),
                "Net value": round(row["net_value"]),
            }
        )
    st.dataframe(pd.DataFrame(scenario_rows), use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="Hotel Cancellation Risk",
        page_icon="Hotel",
        layout="centered",
    )

    st.title("Hotel Booking Cancellation Risk Calculator")
    st.caption(
        "Estimate cancellation probability before arrival and translate the "
        "score into a practical hotel revenue-management action."
    )

    try:
        model = load_cached_model()
    except FileNotFoundError:
        st.error(
            "**Model not found.**\n\n"
            f"Expected model file: `{MODEL_PATH}`\n\n"
            "Run `make train` to create the model artifact, then restart the app."
        )
        st.stop()

    threshold, model_name = load_metrics()
    single_tab, batch_tab, roi_tab = st.tabs(
        ["Single prediction", "Batch scoring", "ROI simulator"]
    )

    with single_tab:
        render_single_prediction_tab(model, threshold)

    with batch_tab:
        render_batch_scoring_tab(model, threshold)

    with roi_tab:
        render_roi_simulator_tab(model, threshold)

    st.divider()
    st.caption(
        f"Model: {model_name} classifier trained on {CLEAN_ROWS:,} cleaned "
        "INN Hotels bookings. This app scores single bookings and CSV batches, "
        "estimates campaign value, and does not retrain the model at startup."
    )


if __name__ == "__main__":
    main()
