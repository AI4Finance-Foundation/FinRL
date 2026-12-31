from __future__ import annotations

import pandas as pd
import pytest
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

from finrl.meta.preprocessor.preprocessors import GroupByScaler

test_dataframe = pd.DataFrame(
    {
        "tic": ["A", "B", "A", "B", "A", "B"],
        "feature_1": [5.0, 3.0, 9.0, 12.0, 0.0, 5.0],
        "feature_2": [9.0, 11.0, 7.0, 3.0, 9.0, 13.0],
    }
)


def test_fit_transform():
    scaler = GroupByScaler(by="tic")
    transformed_df = scaler.fit_transform(test_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        5 / 9,
        1 / 4,
        1.0,
        1.0,
        0.0,
        5 / 12,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        1.0,
        11 / 13,
        7 / 9,
        3 / 13,
        1.0,
        1.0,
    ]


def test_fit_transform_specific_column():
    scaler = GroupByScaler(by="tic", columns=["feature_1"])
    transformed_df = scaler.fit_transform(test_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        5 / 9,
        1 / 4,
        1.0,
        1.0,
        0.0,
        5 / 12,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        9.0,
        11.0,
        7.0,
        3.0,
        9.0,
        13.0,
    ]


def test_fit_transform_other_df():
    scaler = GroupByScaler(by="tic")
    scaler.fit(test_dataframe)
    another_dataframe = pd.DataFrame(
        {
            "tic": ["A", "B", "A", "B"],
            "feature_1": [7.0, 5.0, 8.0, 10.0],
            "feature_2": [1.0, 3.0, 2.0, 5.0],
        }
    )
    transformed_df = scaler.transform(another_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        7 / 9,
        5 / 12,
        8 / 9,
        5 / 6,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        1 / 9,
        3 / 13,
        2 / 9,
        5 / 13,
    ]


def test_minmax_fit_transform():
    scaler = GroupByScaler(by="tic", scaler=MinMaxScaler)
    transformed_df = scaler.fit_transform(test_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        5 / 9,
        0.0,
        1.0,
        1.0,
        0.0,
        2 / 9,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        1.0,
        4 / 5,
        0.0,
        0.0,
        1.0,
        1.0,
    ]


def test_minmax_fit_transform_specific_column():
    scaler = GroupByScaler(by="tic", scaler=MinMaxScaler, columns=["feature_1"])
    transformed_df = scaler.fit_transform(test_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        5 / 9,
        0.0,
        1.0,
        1.0,
        0.0,
        2 / 9,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        9.0,
        11.0,
        7.0,
        3.0,
        9.0,
        13.0,
    ]


def test_minmax_fit_transform_other_df():
    scaler = GroupByScaler(by="tic", scaler=MinMaxScaler)
    scaler.fit(test_dataframe)
    another_dataframe = pd.DataFrame(
        {
            "tic": ["A", "B", "A", "B"],
            "feature_1": [7.0, 5.0, 8.0, 10.0],
            "feature_2": [1.0, 3.0, 2.0, 5.0],
        }
    )
    transformed_df = scaler.transform(another_dataframe)
    assert pytest.approx(transformed_df["feature_1"].tolist()) == [
        7 / 9,
        2 / 9,
        8 / 9,
        7 / 9,
    ]
    assert pytest.approx(transformed_df["feature_2"].tolist()) == [
        -3.0,
        0.0,
        -5 / 2,
        0.2,
    ]


def test_fit_transform_upcasts_integer_and_float32_columns():
    data = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
            "close": pd.array(
                [100.0, 120.0, 150.0, 200.0, 220.0, 260.0], dtype="float32"
            ),
            "volume": [1000, 2000, 3000, 4000, 6000, 12000],
            "trades": pd.array([10, 20, 30, 40, 50, 60], dtype="Int64"),
            "unscaled_count": [1, 2, 3, 4, 5, 6],
        }
    )
    original = data.copy()

    transformed = GroupByScaler(
        by="tic",
        scaler=MaxAbsScaler,
        columns=["close", "volume", "trades"],
    ).fit_transform(data)

    pd.testing.assert_frame_equal(data, original)
    assert transformed["close"].tolist() == pytest.approx(
        [2 / 3, 0.8, 1.0, 10 / 13, 11 / 13, 1.0]
    )
    assert transformed["volume"].tolist() == pytest.approx(
        [1 / 3, 2 / 3, 1.0, 1 / 3, 0.5, 1.0]
    )
    assert transformed["trades"].tolist() == pytest.approx(
        [1 / 3, 2 / 3, 1.0, 2 / 3, 5 / 6, 1.0]
    )
    assert transformed["unscaled_count"].tolist() == [1, 2, 3, 4, 5, 6]
    assert transformed["unscaled_count"].dtype == "int64"


def test_transform_on_integer_column_matches_standard_scaler():
    train_df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL", "AAPL"],
            "volume": [1000, 2000, 3000],
        }
    )
    test_df = pd.DataFrame(
        {
            "tic": ["AAPL", "AAPL"],
            "volume": [1500, 2500],
        }
    )

    scaler = GroupByScaler(by="tic", scaler=StandardScaler).fit(train_df)
    transformed = scaler.transform(test_df)

    assert transformed["volume"].tolist() == pytest.approx(
        [-0.6123724356957946, 0.6123724356957946]
    )
    assert test_df["volume"].tolist() == [1500, 2500]
    assert test_df["volume"].dtype == "int64"
