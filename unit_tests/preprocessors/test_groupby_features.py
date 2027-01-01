from __future__ import annotations

import pandas as pd
import pytest
from sklearn.base import clone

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


def test_refit_recomputes_inferred_columns_and_preserves_init_param():
    df1 = pd.DataFrame(
        {
            "tic": ["A", "A", "B", "B"],
            "close": [10.0, 20.0, 100.0, 200.0],
            "volume": [100.0, 200.0, 300.0, 400.0],
        }
    )
    df2 = pd.DataFrame(
        {
            "tic": ["A", "A", "B", "B"],
            "close": [10.0, 20.0, 100.0, 200.0],
            "rsi": [20.0, 80.0, 40.0, 60.0],
        }
    )
    scaler = GroupByScaler(by="tic").fit(df1)

    assert scaler.columns is None
    assert list(scaler.columns_) == ["close", "volume"]

    res2 = scaler.fit_transform(df2)
    assert res2["close"].tolist() == pytest.approx([0.5, 1.0, 0.5, 1.0])
    assert res2["rsi"].tolist() == pytest.approx([0.25, 1.0, 2 / 3, 1.0])
    assert list(scaler.columns_) == ["close", "rsi"]

    res_extra = scaler.fit_transform(df1.assign(rsi=[20.0, 80.0, 40.0, 60.0]))
    assert res_extra["rsi"].tolist() == pytest.approx([0.25, 1.0, 2 / 3, 1.0])

    cloned = clone(GroupByScaler(by="tic").fit(df1))
    assert cloned.columns is None
    assert cloned.fit_transform(df2)["rsi"].tolist() == pytest.approx(
        [0.25, 1.0, 2 / 3, 1.0]
    )


def test_refit_clears_stale_group_scalers_and_preserves_state_on_error():
    df = pd.DataFrame(
        {
            "tic": ["A", "A", "B", "B"],
            "close": [10.0, 20.0, 100.0, 400.0],
        }
    )
    scaler = GroupByScaler(by="tic").fit(df)

    with pytest.raises(ValueError, match="No numeric features.*'tic'"):
        scaler.fit(pd.DataFrame({"tic": ["A", "B"], "label": ["x", "y"]}))
    assert scaler.transform(df)["close"].tolist() == pytest.approx(
        [0.5, 1.0, 0.25, 1.0]
    )

    scaler.fit(df[df["tic"] == "A"])
    assert list(scaler.scalers) == ["A"]
    with pytest.raises(KeyError, match="B"):
        scaler.transform(df)
