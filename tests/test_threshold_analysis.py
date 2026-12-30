import pytest

from notebooks.threshold_analysis import summarize_thresholds


def test_threshold_summary_reports_confusion_counts():
    result = summarize_thresholds([0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9], [0.5])[0]
    assert result["true_positive"] == 2
    assert result["false_positive"] == 1
    assert result["false_negative"] == 0
    assert result["true_negative"] == 1
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 1


def test_threshold_summary_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal non-empty"):
        summarize_thresholds([0, 1], [0.2])


def test_threshold_summary_rejects_single_class():
    with pytest.raises(ValueError, match="both target classes"):
        summarize_thresholds([0, 0], [0.1, 0.2])


def test_threshold_summary_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="strictly between"):
        summarize_thresholds([0, 1], [0.1, 0.9], [1.0])

def test_threshold_summary_rejects_probability_outside_range():
    with pytest.raises(ValueError, match="between 0 and 1"):
        summarize_thresholds([0, 1], [0.1, 1.2], [0.5])


def test_threshold_summary_reports_zero_precision_without_positive_predictions():
    result = summarize_thresholds([0, 1], [0.1, 0.2], [0.9])[0]
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
