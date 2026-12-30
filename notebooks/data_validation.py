"""Dataset validation helpers shared by churn analysis scripts."""


def validate_churn_frame(frame):
    """Validate the minimum schema and target contract for a churn dataset."""
    missing = sorted({"Exited"}.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required dataset columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The churn dataset contains no rows.")
    target = frame["Exited"]
    if target.isna().any():
        raise ValueError("Target column 'Exited' cannot contain missing values.")
    values = set(target.unique())
    if not values.issubset({0, 1}):
        raise ValueError("Target column 'Exited' must contain only 0/1 labels.")
    if len(values) < 2:
        raise ValueError("Target column 'Exited' must contain both classes.")
    return frame
