from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.preprocessor.preprocessors import GroupByScaler


def test_numeric_group_labels_are_not_scaled_into_another_group():
    data = pd.DataFrame({"id": [2, 1, 2, 1], "close": [5.0, 30.0, 10.0, 60.0]})
    result = GroupByScaler(by="id").fit_transform(data)

    pd.testing.assert_series_equal(result["id"], data["id"])
    assert result["close"].tolist() == pytest.approx([0.5, 0.5, 1.0, 1.0])


def test_default_scaling_keeps_dates_categories_and_flags():
    data = pd.DataFrame(
        {
            "tic": ["A", "A"],
            "date": pd.date_range("2025-01-01", periods=2),
            "sector": pd.Categorical(["tech", "tech"]),
            "is_member": [True, False],
            "close": [10.0, 20.0],
        }
    )
    result = GroupByScaler(by="tic").fit_transform(data)

    pd.testing.assert_frame_equal(
        result.drop(columns="close"), data.drop(columns="close")
    )
    assert result["close"].tolist() == pytest.approx([0.5, 1.0])


def test_numeric_group_key_alone_is_not_a_feature():
    data = pd.DataFrame({"id": [2, 1], "label": ["A", "B"]})
    scaler = GroupByScaler(by="id")
    with pytest.raises(ValueError, match="No numeric features.*'id'"):
        scaler.fit(data)

    result = scaler.fit_transform(data.assign(close=[5.0, 10.0]))
    assert result["close"].tolist() == [1.0, 1.0]
