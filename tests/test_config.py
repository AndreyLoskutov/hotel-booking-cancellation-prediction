"""Tests for project-wide configuration assumptions."""

from src import config
from src.predict import get_risk_level


def test_model_and_data_paths_stay_inside_project_root():
    """Configured local paths must resolve under the repository root."""
    root = config.ROOT.resolve()
    for path in [
        config.DATA_RAW,
        config.DATA_PROC,
        config.MODEL_PATH,
        config.METRICS_PATH,
        config.FIGURES_DIR,
    ]:
        assert path.resolve().is_relative_to(root), f"{path} escapes project root"


def test_post_outcome_columns_not_in_model_features():
    """Hotel post-outcome status fields must not be model inputs."""
    leakage_columns = {"reservation_status", "reservation_status_date"}
    assert leakage_columns.isdisjoint(config.ALL_FEATURES)
    assert leakage_columns.isdisjoint(config.REQUIRED_COLUMNS)


def test_required_columns_are_unique():
    """Duplicate feature names can silently break preprocessing."""
    assert len(config.REQUIRED_COLUMNS) == len(set(config.REQUIRED_COLUMNS))


def test_risk_thresholds_match_predict_helper_boundaries():
    """Risk tiers should use the centralized thresholds from config.py."""
    assert get_risk_level(config.LOW_RISK_THRESHOLD - 0.001) == "Low"
    assert get_risk_level(config.LOW_RISK_THRESHOLD) == "Medium"
    assert get_risk_level(config.HIGH_RISK_THRESHOLD - 0.001) == "Medium"
    assert get_risk_level(config.HIGH_RISK_THRESHOLD) == "High"
