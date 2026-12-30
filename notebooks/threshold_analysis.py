"""Threshold analysis utilities for binary churn predictions."""


def summarize_thresholds(y_true, probabilities, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Return precision, recall and confusion counts for each probability threshold."""
    if len(y_true) != len(probabilities) or not y_true:
        raise ValueError("Targets and probabilities must have equal non-empty lengths.")
    if not set(y_true).issubset({0, 1}):
        raise ValueError("Targets must contain only binary labels 0 and 1.")
    if len(set(y_true)) < 2:
        raise ValueError("Threshold analysis requires both target classes.")
    if not thresholds or any(not 0 < float(t) < 1 for t in thresholds):
        raise ValueError("Thresholds must be non-empty values strictly between 0 and 1.")
    if any(not 0 <= float(p) <= 1 for p in probabilities):
        raise ValueError("Probabilities must be between 0 and 1.")
    results = []
    for threshold in thresholds:
        predicted = [int(float(p) >= threshold) for p in probabilities]
        tp = sum(a == 1 and p == 1 for a, p in zip(y_true, predicted))
        fp = sum(a == 0 and p == 1 for a, p in zip(y_true, predicted))
        fn = sum(a == 1 and p == 0 for a, p in zip(y_true, predicted))
        tn = sum(a == 0 and p == 0 for a, p in zip(y_true, predicted))
        results.append({
            "threshold": float(threshold), "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "true_negative": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        })
    return results
