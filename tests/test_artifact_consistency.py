"""Guard against metric drift across release-facing artifacts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _read_text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _fmt_metric(value: float) -> str:
    return f"{value:.4f}"


def test_release_artifacts_share_final_model_metrics():
    metrics = _read_json("reports/metrics.json")
    metadata = _read_json("models/model_metadata.json")
    readme = _read_text("README.md")
    model_card = _read_text("reports/model_card.md")

    assert metrics["model"] == "XGBoost"
    assert "XGBoost" in metadata["model_type"]
    assert metadata["decision_threshold"] == metrics["threshold"]
    assert metadata["f1_threshold"] == metrics["f1_threshold"]
    assert metadata["threshold_policy"] == metrics["threshold_policy"]
    assert (
        metadata["segment_error_analysis_artifact"]
        == metrics["segment_error_analysis_artifact"]
    )
    assert metadata["time_based_sensitivity"] == metrics["time_based_sensitivity"]

    validation_pairs = {
        "f1": "val_f1",
        "roc_auc": "val_auc",
        "pr_auc": "val_pr_auc",
        "precision": "val_precision",
        "recall": "val_recall",
    }
    for metadata_key, metrics_key in validation_pairs.items():
        assert metadata["validation_metrics"][metadata_key] == metrics[metrics_key]

    test_pairs = {
        "f1": "test_f1",
        "roc_auc": "test_auc",
        "pr_auc": "test_pr_auc",
        "precision": "test_precision",
        "recall": "test_recall",
    }
    for metadata_key, metrics_key in test_pairs.items():
        assert metadata["test_metrics"][metadata_key] == metrics[metrics_key]

    shared_metric_keys = [
        "val_f1",
        "val_auc",
        "val_pr_auc",
        "val_precision",
        "val_recall",
        "test_f1",
        "test_auc",
        "test_pr_auc",
        "test_precision",
        "test_recall",
    ]
    temporal = metrics["time_based_sensitivity"]
    for artifact_text in (readme, model_card):
        assert metrics["threshold_policy"] in artifact_text
        assert metrics["segment_error_analysis_artifact"] in artifact_text
        assert f"{metrics['threshold']:.2f}" in artifact_text
        assert f"{metrics['f1_threshold']:.2f}" in artifact_text
        assert f"{temporal['threshold']:.2f}" in artifact_text
        assert _fmt_metric(temporal["test_auc"]) in artifact_text
        assert _fmt_metric(temporal["test_pr_auc"]) in artifact_text
        assert _fmt_metric(temporal["test_f1"]) in artifact_text
        for key in shared_metric_keys:
            assert _fmt_metric(metrics[key]) in artifact_text
