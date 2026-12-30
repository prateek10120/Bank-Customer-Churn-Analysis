"""Small, testable helpers for evaluating binary churn classifiers."""
import math

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


def build_classification_metrics(y_true, y_pred, y_probability, row_count, train_count):
    """Return JSON-serializable held-out metrics with explicit split sizes."""
    if len(y_true) != len(y_pred) or len(y_true) != len(y_probability):
        raise ValueError("Targets, predictions and probabilities must have equal lengths.")
    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")
    if (not isinstance(row_count, int) or isinstance(row_count, bool) or
            not isinstance(train_count, int) or isinstance(train_count, bool) or
            row_count < 0 or train_count < 0 or train_count + len(y_true) > row_count):
        raise ValueError("Split sizes must be non-negative integers and cannot exceed the dataset size.")
    if not set(y_true).issubset({0, 1}):
        raise ValueError("Targets must contain only binary labels 0 and 1.")
    if not set(y_pred).issubset({0, 1}):
        raise ValueError("Predictions must contain only binary labels 0 and 1.")
    probabilities = [float(value) for value in y_probability]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("Predicted probabilities must be finite values between 0 and 1.")
    if len(set(y_true)) < 2:
        raise ValueError("ROC-AUC requires both target classes in the evaluation data.")
    return {
        "rows": int(row_count),
        "train_rows": int(train_count),
        "test_rows": int(len(y_true)),
        "positive_class": "Exited = 1",
        "negative_class": "Exited = 0",
        "class_distribution": {
            "negative": int(sum(value == 0 for value in y_true)),
            "positive": int(sum(value == 1 for value in y_true)),
        },
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
