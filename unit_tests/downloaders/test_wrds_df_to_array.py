from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.data_processor import DataProcessor
from finrl.meta.data_processors.processor_wrds import WrdsProcessor


def _sample_wrds_features() -> dict[str, list]:
    return {
        "date": pd.to_datetime(
            [
                "2021-01-04 09:30:00",
                "2021-01-04 09:31:00",
                "2021-01-04 09:30:00",
                "2021-01-04 09:31:00",
            ]
        ),
        "tic": ["AAPL", "AAPL", "MSFT", "MSFT"],
        "close": [130.0, 131.0, 210.0, 211.0],
        "macd": [0.5, 0.6, -0.2, -0.1],
        "rsi_30": [55.0, np.nan, 48.0, 50.0],
        "turbulence": [0.0, 1.25, 0.0, 1.25],
        "VIXY": [22.5, 23.0, 22.5, 23.0],
    }


def test_wrds_data_processor_df_to_array_with_vix(monkeypatch):
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_wrds.wrds.Connection",
        lambda: object(),
    )
    dp = DataProcessor("wrds", tech_indicator=["macd", "rsi_30"])
    df = pd.DataFrame(_sample_wrds_features()).drop(columns=["turbulence"])

    price_array, tech_array, turbulence_array = dp.df_to_array(df, if_vix=True)

    np.testing.assert_allclose(price_array, [[130.0, 210.0], [131.0, 211.0]])
    np.testing.assert_allclose(
        tech_array,
        [[0.5, 55.0, -0.2, 48.0], [0.6, 0.0, -0.1, 50.0]],
    )
    np.testing.assert_allclose(turbulence_array, [22.5, 23.0])


def test_wrds_data_processor_df_to_array_with_turbulence(monkeypatch):
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_wrds.wrds.Connection",
        lambda: object(),
    )
    dp = DataProcessor("wrds", tech_indicator=["macd"])
    df = pd.DataFrame(_sample_wrds_features()).drop(columns=["VIXY"])

    price_array, tech_array, turbulence_array = dp.df_to_array(df, if_vix=False)

    np.testing.assert_allclose(price_array, [[130.0, 210.0], [131.0, 211.0]])
    np.testing.assert_allclose(tech_array, [[0.5, -0.2], [0.6, -0.1]])
    np.testing.assert_allclose(turbulence_array, [0.0, 1.25])


def test_wrds_df_to_array_preserves_two_arg_default_and_sorts_dates():
    proc = WrdsProcessor(if_offline=True)
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                ]
            ),
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "close": [131.0, 130.0, 210.0, 211.0],
            "macd": [0.6, 0.5, -0.2, -0.1],
            "turbulence": [1.5, 0.0, 1.5, 0.0],
        }
    )

    price_array, tech_array, turbulence_array = proc.df_to_array(df, ["macd"])

    np.testing.assert_allclose(price_array, [[130.0, 210.0], [131.0, 211.0]])
    np.testing.assert_allclose(tech_array, [[0.5, -0.2], [0.6, -0.1]])
    np.testing.assert_allclose(turbulence_array, [0.0, 1.5])

    intraday = df.rename(columns={"date": "time"})
    intraday["date"] = intraday["time"].dt.date
    result = proc.df_to_array(intraday, ["macd"])
    for actual, expected in zip(result, (price_array, tech_array, turbulence_array)):
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("invalid", [None, "2021-01-04 09:30", "2021-01-04 09:32"])
def test_wrds_arrays_reject_missing_duplicate_or_misaligned_times(invalid):
    df = pd.DataFrame(_sample_wrds_features())
    df.loc[3, "date"] = pd.Timestamp(invalid) if invalid else pd.NaT

    with pytest.raises(ValueError, match="one bar per ticker"):
        WrdsProcessor(if_offline=True).df_to_array(df, ["macd"])
