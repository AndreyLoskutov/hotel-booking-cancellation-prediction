"""Tests for validation-threshold selection in src.train."""

import numpy as np

from src.train import (
    _best_threshold_f1_from_probas,
    _cost_aware_threshold_from_probas,
)


def test_cost_aware_threshold_can_differ_from_f1_threshold():
    """Cost-aware policy should be able to prefer recall over F1."""
    y_true = np.array([1, 1, 1, 0, 0, 0])
    probas = np.array([0.90, 0.80, 0.25, 0.40, 0.39, 0.38])

    f1_threshold = _best_threshold_f1_from_probas(probas, y_true)
    cost_threshold = _cost_aware_threshold_from_probas(
        probas,
        y_true,
        false_negative_cost=5,
        false_positive_cost=1,
    )

    assert f1_threshold == 0.41
    assert cost_threshold == 0.05
    assert cost_threshold < f1_threshold

