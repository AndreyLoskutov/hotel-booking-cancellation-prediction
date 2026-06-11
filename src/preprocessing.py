"""Data loading, cleaning, feature engineering, and train/val/test splitting.

All preprocessing is encapsulated in an sklearn Pipeline so that the same
transformations applied to training data are safely applied to validation
and test data without leakage.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DROP_COLS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REQUIRED_COLUMNS,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)

# ---------------------------------------------------------------------------
# Loading & validation
# ---------------------------------------------------------------------------

def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV and validate that all required columns are present.

    Parameters
    ----------
    path : str or Path
        Path to ``INNHotelsGroup.csv``.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with all original columns intact.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at *path*.
    ValueError
        If any required column is missing from the CSV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Place INNHotelsGroup.csv in data/raw/ and run `make train`."
        )

    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}\n"
            f"Found columns: {df.columns.tolist()}"
        )

    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataframe.

    Steps applied:
    1. Drop identifier columns (``Booking_ID``).
    2. Drop duplicate rows.
    3. Encode the binary target: ``Canceled`` -> 1, ``Not_Canceled`` -> 0.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe returned by :func:`load_data`.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe ready for splitting and pipeline fit.
    """
    df = df.copy()

    # Drop identifier columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        print(f"  Dropped {before - len(df)} duplicate rows.")

    # Encode target to 0/1
    df[TARGET] = (df[TARGET] == "Canceled").astype(int)

    return df


# ---------------------------------------------------------------------------
# sklearn Pipeline
# ---------------------------------------------------------------------------

def build_pipeline(model) -> Pipeline:
    """Wrap a scikit-learn estimator in a full preprocessing + model pipeline.

    The preprocessing step uses a :class:`ColumnTransformer` that applies:
    - :class:`OneHotEncoder` (``handle_unknown='ignore'``) to categorical features.
    - :class:`StandardScaler` to numeric features.

    Fitting the pipeline on training data only guarantees no data leakage
    into validation or test sets.

    Parameters
    ----------
    model : sklearn estimator
        Any classifier that implements ``fit`` / ``predict`` / ``predict_proba``.

    Returns
    -------
    Pipeline
        Unfitted pipeline with steps ``('preprocessor', ColumnTransformer)``
        and ``('model', model)``.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


# ---------------------------------------------------------------------------
# Train / Validation / Test split
# ---------------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Stratified 60 / 20 / 20 train / validation / test split.

    Stratification preserves the ~33 % cancellation rate across all three
    splits, preventing optimistic metric estimates caused by class-imbalance
    drift.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe containing both features and the encoded target.

    Returns
    -------
    X_train, X_val, X_test : pd.DataFrame
        Feature subsets for train, validation, and test sets.
    y_train, y_val, y_test : pd.Series
        Target subsets for train, validation, and test sets.
    """
    X = df[ALL_FEATURES]
    y = df[TARGET]

    # Step 1: carve out 20 % test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Step 2: split remaining 80 % into 60 % train / 20 % val
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )

    print(
        f"  Split sizes - train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}"
    )
    print(
        f"  Cancellation rate - train: {y_train.mean():.1%} | val: {y_val.mean():.1%} | test: {y_test.mean():.1%}"
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def _arrival_sort_key(df: pd.DataFrame) -> pd.Series:
    """Build a sortable arrival-date key from raw year, month, and day fields.

    The INN Hotels dataset includes a few non-calendar-valid month/day
    combinations. For a temporal sensitivity split, the raw field ordering is
    still useful, so this helper avoids strict date parsing.
    """
    return (
        df["arrival_year"].astype(int) * 10_000
        + df["arrival_month"].astype(int) * 100
        + df["arrival_date"].astype(int)
    )


def _arrival_date_labels(df: pd.DataFrame) -> pd.Series:
    """Return zero-padded raw arrival-date labels for reporting."""
    year = df["arrival_year"].astype(int).astype(str)
    month = df["arrival_month"].astype(int).astype(str).str.zfill(2)
    day = df["arrival_date"].astype(int).astype(str).str.zfill(2)
    return year + "-" + month + "-" + day


def split_data_time_based(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Chronological 60 / 20 / 20 split for temporal sensitivity checks.

    The rows are sorted by reconstructed arrival date. The earliest 60 % are
    used for training, the next 20 % for validation and threshold tuning, and
    the latest 20 % for a forward-looking test check.
    """
    sorted_df = df.copy()
    sorted_df["_arrival_sort_key"] = _arrival_sort_key(sorted_df)
    sorted_df = sorted_df.sort_values(
        ["_arrival_sort_key", "arrival_year", "arrival_month", "arrival_date"],
        kind="mergesort",
    ).reset_index(drop=True)

    n_rows = len(sorted_df)
    train_end = int(0.60 * n_rows)
    val_end = int(0.80 * n_rows)

    train_df = sorted_df.iloc[:train_end]
    val_df = sorted_df.iloc[train_end:val_end]
    test_df = sorted_df.iloc[val_end:]

    X_train = train_df[ALL_FEATURES]
    X_val = val_df[ALL_FEATURES]
    X_test = test_df[ALL_FEATURES]
    y_train = train_df[TARGET]
    y_val = val_df[TARGET]
    y_test = test_df[TARGET]

    print(
        f"  Time split sizes - train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}"
    )
    print(
        f"  Time split cancellation rate - train: {y_train.mean():.1%} | val: {y_val.mean():.1%} | test: {y_test.mean():.1%}"
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
