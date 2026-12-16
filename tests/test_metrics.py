"""Tests for the NumPy metric implementations."""

from __future__ import annotations

import numpy as np
import pytest
from src.training.metrics import (
    accuracy_score,
    compute_metrics,
    confusion_matrix,
    per_class_metrics,
    top_k_accuracy,
)


def test_accuracy_score_basic() -> None:
    assert accuracy_score([0, 1, 2, 2], [0, 2, 2, 2]) == 0.75
    assert accuracy_score([], []) == 0.0


def test_confusion_matrix_counts() -> None:
    matrix = confusion_matrix([0, 0, 1, 1], [0, 1, 0, 1], num_classes=2)
    assert matrix.tolist() == [[1, 1], [1, 1]]


def test_per_class_metrics_on_known_matrix() -> None:
    matrix = np.array([[5, 1], [2, 2]])
    precision, recall, f1, support = per_class_metrics(matrix)
    assert support.tolist() == [6.0, 4.0]
    assert precision[0] == pytest.approx(5 / 7)
    assert recall[0] == pytest.approx(5 / 6)
    # Class 1: tp=2, predicted=3, support=4 -> precision 2/3, recall 2/4.
    expected_f1 = 2 * (2 / 3) * (2 / 4) / ((2 / 3) + (2 / 4))
    assert f1[1] == pytest.approx(expected_f1)


def test_perfect_predictions_give_unit_metrics() -> None:
    metrics = compute_metrics([0, 1, 2], [0, 1, 2], num_classes=3, class_names=["a", "b", "c"])
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["per_class"][0]["class_name"] == "a"
    assert metrics["num_samples"] == 3


def test_compute_metrics_reports_zero_for_absent_classes() -> None:
    metrics = compute_metrics([0, 0], [0, 0], num_classes=3)
    assert metrics["per_class"][2]["support"] == 0
    assert metrics["per_class"][2]["precision"] == 0.0


def test_top_k_accuracy() -> None:
    logits = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.1, 0.2, 0.7]])
    assert top_k_accuracy(logits, [1, 0, 2], k=1) == 1.0
    assert top_k_accuracy(logits, [2, 2, 2], k=2) == pytest.approx(1 / 3)
