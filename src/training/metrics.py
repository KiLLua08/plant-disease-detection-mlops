"""Metric implementations shared by training and evaluation.

Implemented with NumPy only (no scikit-learn dependency) so the metrics stay
easy to test and easy to explain during the defence.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Return the fraction of correct predictions."""
    truth = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if truth.size == 0:
        return 0.0
    return float((truth == pred).mean())


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Return a ``(num_classes, num_classes)`` confusion matrix.

    Row = true class, column = predicted class.
    """
    truth = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for actual, predicted in zip(truth, pred, strict=True):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def per_class_metrics(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(precision, recall, f1, support)`` per class from a matrix."""
    support = matrix.sum(axis=1).astype(np.float64)
    true_positive = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)

    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    return precision, recall, f1, support


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int,
    class_names: Sequence[str] | None = None,
) -> dict:
    """Return accuracy, macro precision/recall/F1, per-class rows and the matrix.

    Macro averaging gives every class the same weight, which matters because
    PlantVillage classes have very different image counts.
    """
    truth = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    matrix = confusion_matrix(truth, pred, num_classes)
    precision, recall, f1, support = per_class_metrics(matrix)
    names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]

    per_class = [
        {
            "class_index": index,
            "class_name": names[index] if index < len(names) else str(index),
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index in range(num_classes)
    ]

    return {
        "accuracy": round(accuracy_score(truth, pred), 4),
        "precision_macro": round(float(precision.mean()), 4),
        "recall_macro": round(float(recall.mean()), 4),
        "f1_macro": round(float(f1.mean()), 4),
        "num_samples": int(truth.size),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def top_k_accuracy(logits: np.ndarray, y_true: Sequence[int], k: int = 3) -> float:
    """Return top-k accuracy for a ``(N, C)`` score matrix."""
    scores = np.asarray(logits, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int64)
    if scores.size == 0:
        return 0.0
    k = min(k, scores.shape[1])
    top = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean([truth[i] in top[i] for i in range(len(truth))]))
