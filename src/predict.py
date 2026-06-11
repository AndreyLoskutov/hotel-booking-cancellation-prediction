"""Inference helpers used by the Streamlit app and evaluation scripts.

All prediction logic is centralised here so the app and the evaluation
module stay thin and consistent.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.config import HIGH_RISK_THRESHOLD, LOW_RISK_THRESHOLD, MODEL_PATH

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(path: str | Path = MODEL_PATH):
    """Load the trained pipeline from disk.

    Parameters
    ----------
    path : str or Path
        Path to a ``joblib``-serialised sklearn Pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted pipeline ready for inference.

    Raises
    ------
    FileNotFoundError
        With a clear remediation message if the file is absent.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at '{path}'.\n"
            "Run `make train` to train the model first."
        )
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_proba(pipeline, input_df: pd.DataFrame) -> float:
    """Return the cancellation probability for a single booking row.

    Parameters
    ----------
    pipeline : fitted sklearn Pipeline
    input_df : pd.DataFrame
        Single-row DataFrame with feature columns matching the training schema.

    Returns
    -------
    float
        Probability of cancellation in [0, 1].
    """
    return float(pipeline.predict_proba(input_df)[0, 1])


def predict_class(pipeline, input_df: pd.DataFrame, threshold: float = 0.5) -> int:
    """Return the predicted class (0 = Not Canceled, 1 = Canceled).

    Parameters
    ----------
    pipeline : fitted sklearn Pipeline
    input_df : pd.DataFrame
        Single-row DataFrame with feature columns matching the training schema.
    threshold : float
        Decision threshold; defaults to 0.5 but should match the optimal
        threshold stored in ``reports/metrics.json``.

    Returns
    -------
    int
        0 or 1.
    """
    proba = predict_proba(pipeline, input_df)
    return int(proba >= threshold)


def get_risk_level(proba: float) -> str:
    """Map a cancellation probability to a business risk tier.

    Thresholds are aligned with the refund-policy recommendations:
    - High  (≥ 65 %): recommend non-refundable rate or large deposit
    - Medium (35–64 %): recommend partial deposit
    - Low   (< 35 %): standard flexible booking

    Parameters
    ----------
    proba : float
        Cancellation probability in [0, 1].

    Returns
    -------
    str
        ``"High"``, ``"Medium"``, or ``"Low"``.
    """
    if proba >= HIGH_RISK_THRESHOLD:
        return "High"
    elif proba >= LOW_RISK_THRESHOLD:
        return "Medium"
    return "Low"
