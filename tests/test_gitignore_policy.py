"""Tests for repository ignore policy around deployable model artifacts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_canonical_model_artifact_is_not_ambiguous_in_gitignore():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "*.joblib" in gitignore
    assert "models/*.joblib" in gitignore
    assert "!models/cancellation_model.joblib" in gitignore
