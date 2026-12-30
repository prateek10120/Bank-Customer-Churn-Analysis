"""Small, testable helpers for evaluating binary churn classifiers."""
from sklearn.metrics import classification_report, roc_auc_score


def build_classification_metrics(y_true, y_pred, y_probability, row_count, train_count):
    """Return JSON-serializable held-out metrics with explicit split sizes."""
    if len(y_true) != len(y_pred) or len(y_true) != len(y_probability):
        raise ValueError("Targets, predictions and probabilities must have equal lengths.")
    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")
    if row_count < 0 or train_count < 0 or train_count + len(y_true) > row_count:
        raise ValueError("Split sizes must be non-negative and cannot exceed the dataset size.")
    if not set(y_true).issubset({0, 1}):
        raise ValueError("Targets must contain only binary labels 0 and 1.")
    if any(not 0 <= float(value) <= 1 for value in y_probability):
        raise ValueError("Predicted probabilities must be between 0 and 1.")
    if len(set(y_true)) < 2:
        raise ValueError("ROC-AUC requires both target classes in the evaluation data.")
    return {
        "rows": int(row_count),
        "train_rows": int(train_count),
        "test_rows": int(len(y_true)),
        "positive_class": "Exited = 1",
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }
