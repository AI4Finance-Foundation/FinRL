from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.data_processors.processor_wrds import WrdsProcessor


def test_wrds_clean_data_does_not_wrap_last_row_into_first_bar():
    proc = WrdsProcessor(if_offline=True)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:32:00",
                ]
            ),
            "open": [np.nan, 100.0, 200.0],
            "high": [np.nan, 100.0, 200.0],
            "low": [np.nan, 100.0, 200.0],
            "close": [np.nan, 100.0, 200.0],
            "volume": [0, 10, 20],
            "tic": ["AAPL", "AAPL", "AAPL"],
        }
    )

    cleaned = proc.clean_data(df)

    assert cleaned.loc[0, "time"] == pd.Timestamp("2021-01-04 09:30:00")
    assert cleaned.loc[0, ["open", "high", "low", "close"]].tolist() == [
        100.0,
        100.0,
        100.0,
        100.0,
    ]
    assert cleaned.loc[0, "volume"] == 0


def test_wrds_clean_data_does_not_leak_last_ticker_into_first_ticker():
    proc = WrdsProcessor(if_offline=True)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:32:00",
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:32:00",
                ]
            ),
            "open": [100.0, 105.0, 200.0, 210.0, 215.0],
            "high": [100.0, 105.0, 200.0, 210.0, 215.0],
            "low": [100.0, 105.0, 200.0, 210.0, 215.0],
            "close": [100.0, 105.0, 200.0, 210.0, 215.0],
            "volume": [10, 20, 30, 40, 50],
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
        }
    )

    cleaned = proc.clean_data(df)

    aapl_open = cleaned[
        (cleaned["tic"] == "AAPL")
        & (cleaned["time"] == pd.Timestamp("2021-01-04 09:30:00"))
    ]
    assert len(aapl_open) == 1
    assert aapl_open[["open", "high", "low", "close"]].iloc[0].tolist() == [
        100.0,
        100.0,
        100.0,
        100.0,
    ]
    assert aapl_open["volume"].iloc[0] == 0


def test_wrds_clean_data_fills_leading_bars_per_ticker_and_handles_tail_and_head():
    proc = WrdsProcessor(if_offline=True)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:32:00",
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                ]
            ),
            "open": [100.0, 105.0, 200.0, 210.0],
            "high": [100.0, 105.0, 200.0, 210.0],
            "low": [100.0, 105.0, 200.0, 210.0],
            "close": [100.0, 105.0, 200.0, 210.0],
            "volume": [10, 20, 30, 40],
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT"],
        }
    )

    cleaned = proc.clean_data(df)

    assert cleaned.loc[0, "tic"] == "AAPL"
    assert cleaned.loc[0, "time"] == pd.Timestamp("2021-01-04 09:30:00")
    assert cleaned.loc[0, "close"] == pytest.approx(100.0)
    assert cleaned.loc[0, "volume"] == 0
    assert cleaned.loc[5, "tic"] == "MSFT"
    assert cleaned.loc[5, "time"] == pd.Timestamp("2021-01-04 09:32:00")
    assert cleaned.loc[5, "close"] == pytest.approx(210.0)
    assert cleaned.loc[5, "volume"] == 0


def test_wrds_clean_data_fills_multiple_leading_zero_volume_bars_for_later_ticker():
    proc = WrdsProcessor(if_offline=True)
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(
                [
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:30:00",
                    "2021-01-04 09:31:00",
                    "2021-01-04 09:32:00",
                ]
            ),
            "open": [100.0, 105.0, np.nan, np.nan, 215.0],
            "high": [100.0, 105.0, np.nan, np.nan, 215.0],
            "low": [100.0, 105.0, np.nan, np.nan, 215.0],
            "close": [100.0, 105.0, np.nan, np.nan, 215.0],
            "volume": [10, 20, 0, 0, 50],
            "tic": ["AAPL", "AAPL", "MSFT", "MSFT", "MSFT"],
        }
    )

    cleaned = proc.clean_data(df)

    msft_leading = cleaned[
        (cleaned["tic"] == "MSFT")
        & (cleaned["time"] < pd.Timestamp("2021-01-04 09:32:00"))
    ]
    assert msft_leading["close"].tolist() == pytest.approx([215.0, 215.0])
    assert msft_leading["open"].tolist() == pytest.approx([215.0, 215.0])
    assert msft_leading["volume"].tolist() == [0, 0]
