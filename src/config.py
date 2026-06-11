"""Project-wide configuration - paths, constants, and feature lists.

All other modules import from here so path and feature changes are made
in exactly one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = ROOT / "data" / "raw" / "INNHotelsGroup.csv"
DATA_PROC = ROOT / "data" / "processed"

MODEL_PATH = ROOT / "models" / "cancellation_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
FIGURES_DIR = ROOT / "reports" / "figures"
SEGMENT_ERROR_PATH = ROOT / "reports" / "segment_error_analysis.json"

# ---------------------------------------------------------------------------
# App / reporting constants
# ---------------------------------------------------------------------------
PROJECT_DISPLAY_NAME = "Hotel Booking Cancellation Risk Scoring"
MODEL_DISPLAY_NAME = "XGBoost"

RAW_ROWS = 36_275
CLEAN_ROWS = 26_000
RAW_COLUMNS = 19
CLEAN_COLUMNS = 18
DATA_PERIOD = "2017-2018"

DEFAULT_DECISION_THRESHOLD = 0.50
LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.65

# ---------------------------------------------------------------------------
# Modelling constants
# ---------------------------------------------------------------------------
TARGET = "booking_status"
RANDOM_STATE = 42

# Stratified split: 60 % train / 20 % val / 20 % test
TEST_SIZE = 0.20          # fraction of full dataset held out as test
VAL_SIZE = 0.25           # fraction of remaining (train+val) used as val
                          # 0.25 × 0.80 = 0.20 of total → 60 / 20 / 20

# ---------------------------------------------------------------------------
# Feature lists  (derived from the actual INNHotelsGroup.csv schema)
# ---------------------------------------------------------------------------
DROP_COLS = ["Booking_ID"]          # identifier, not a feature

CATEGORICAL_FEATURES = [
    "type_of_meal_plan",
    "room_type_reserved",
    "market_segment_type",
]

NUMERIC_FEATURES = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "required_car_parking_space",
    "lead_time",
    "arrival_year",
    "arrival_month",
    "arrival_date",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
REQUIRED_COLUMNS = ALL_FEATURES + [TARGET]
