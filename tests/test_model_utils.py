import math

import pytest

from notebooks.model_utils import build_classification_metrics


def test_metrics_include_split_sizes_and_auc():
    result = build_classification_metrics(
        [0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9], 20, 16
    )
    assert result["rows"] == 20
    assert result["train_rows"] == 16
    assert result["test_rows"] == 4
    assert result["class_distribution"] == {"negative": 2, "positive": 2}
    assert 0 <= result["roc_auc"] <= 1
    assert "1" in result["classification_report"]
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        build_classification_metrics([0, 1], [0], [0.2, 0.8], 2, 1)


def test_metrics_reject_empty_evaluation_data():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_classification_metrics([], [], [], 0, 0)


def test_metrics_reject_single_class_auc():
    with pytest.raises(ValueError, match="both target classes"):
        build_classification_metrics([0, 0], [0, 0], [0.1, 0.2], 2, 0)


def test_metrics_reject_invalid_split_sizes():
    with pytest.raises(ValueError, match="Split sizes"):
        build_classification_metrics([0, 1], [0, 1], [0.2, 0.8], 2, 2)


def test_metrics_reject_non_binary_targets():
    with pytest.raises(ValueError, match="binary labels"):
        build_classification_metrics([0, 2], [0, 1], [0.2, 0.8], 2, 0)


def test_metrics_reject_probabilities_outside_unit_interval():
    with pytest.raises(ValueError, match="finite values between 0 and 1"):
        build_classification_metrics([0, 1], [0, 1], [0.2, 1.2], 2, 0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_metrics_reject_non_finite_probabilities(value):
    with pytest.raises(ValueError, match="finite values"):
        build_classification_metrics([0, 1], [0, 1], [0.2, value], 2, 0)


def test_metrics_reject_non_binary_predictions():
    with pytest.raises(ValueError, match="Predictions"):
        build_classification_metrics([0, 1], [0, 2], [0.2, 0.8], 2, 0)


def test_metrics_reject_fractional_split_counts():
    with pytest.raises(ValueError, match="non-negative integers"):
        build_classification_metrics([0, 1], [0, 1], [0.2, 0.8], 2.5, 0)


def test_confusion_matrix_keeps_both_class_axes_when_predictions_miss_a_class():
    result = build_classification_metrics(
        [0, 0, 1, 1], [0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4], 8, 4
    )
    assert len(result["confusion_matrix"]) == 2
    assert all(len(row) == 2 for row in result["confusion_matrix"])
    assert result["confusion_matrix"] == [[2, 0], [2, 0]]
