import pandas as pd
import pytest

from notebooks.data_validation import validate_churn_frame


def test_validate_churn_frame_accepts_binary_target():
    frame = pd.DataFrame({"Exited": [0, 1], "Age": [28, 45]})
    assert validate_churn_frame(frame) is frame


def test_validate_churn_frame_rejects_missing_target():
    with pytest.raises(ValueError, match="Missing required"):
        validate_churn_frame(pd.DataFrame({"Age": [20]}))


def test_validate_churn_frame_rejects_empty_data():
    with pytest.raises(ValueError, match="no rows"):
        validate_churn_frame(pd.DataFrame({"Exited": []}))


def test_validate_churn_frame_rejects_null_target():
    with pytest.raises(ValueError, match="cannot contain missing"):
        validate_churn_frame(pd.DataFrame({"Exited": [0, None]}))


def test_validate_churn_frame_rejects_non_binary_target():
    with pytest.raises(ValueError, match="only 0/1"):
        validate_churn_frame(pd.DataFrame({"Exited": [0, 2]}))


def test_validate_churn_frame_requires_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        validate_churn_frame(pd.DataFrame({"Exited": [0, 0]}))
