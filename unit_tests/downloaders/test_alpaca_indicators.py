"""Regression tests for AlpacaProcessor.add_technical_indicator timestamp handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt

from finrl.meta.data_processors.processor_alpaca import AlpacaProcessor


def _make_ohlcv_frame(timestamps, tickers, closes):
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "tic": tickers,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [10.0] * len(closes),
        }
    )


def test_add_technical_indicator_does_not_mutate_caller_timestamp_tz():
    processor = AlpacaProcessor(client=object())
    ts_ny = pd.date_range(
        "2024-07-03 09:30", periods=5, freq="min", tz="America/New_York"
    )
    df = _make_ohlcv_frame(
        ts_ny,
        ["AAA"] * 5,
        [100.0, 101.0, 102.0, 103.0, 104.0],
    )
    original = df.copy(deep=True)

    first = processor.add_technical_indicator(df, ["close_2_sma", "macd"])

    pdt.assert_frame_equal(df, original)
    assert first["timestamp"].dtype == original["timestamp"].dtype
    np.testing.assert_allclose(
        first["close_2_sma"].to_numpy(),
        [100.0, 100.5, 101.5, 102.5, 103.5],
    )

    # Re-running on the same caller DataFrame must keep working with identical values.
    second = processor.add_technical_indicator(df, ["close_2_sma"])
    pdt.assert_frame_equal(df, original)
    np.testing.assert_allclose(
        second["close_2_sma"].to_numpy(),
        [100.0, 100.5, 101.5, 102.5, 103.5],
    )


def test_add_technical_indicator_accepts_tz_naive_timestamps():
    processor = AlpacaProcessor(client=object())
    ts_naive = pd.date_range("2024-07-03 09:30", periods=5, freq="min")
    df = _make_ohlcv_frame(
        list(ts_naive) + list(ts_naive),
        ["AAA"] * 5 + ["BBB"] * 5,
        [100.0, 101.0, 102.0, 103.0, 104.0, 200.0, 202.0, 204.0, 206.0, 208.0],
    )
    original = df.copy(deep=True)

    result = processor.add_technical_indicator(df, ["close_2_sma"])

    pdt.assert_frame_equal(df, original)
    assert result["timestamp"].dtype == original["timestamp"].dtype
    np.testing.assert_allclose(
        result.loc[result["tic"] == "AAA", "close_2_sma"].to_numpy(),
        [100.0, 100.5, 101.5, 102.5, 103.5],
    )
    np.testing.assert_allclose(
        result.loc[result["tic"] == "BBB", "close_2_sma"].to_numpy(),
        [200.0, 201.0, 203.0, 205.0, 207.0],
    )


def test_add_technical_indicator_preserves_utc_and_duplicate_index():
    processor = AlpacaProcessor(client=object())
    ts_utc = pd.date_range("2024-07-03 13:30", periods=4, freq="min", tz="UTC")
    df = _make_ohlcv_frame(
        ts_utc,
        ["AAA"] * 4,
        [50.0, 52.0, 54.0, 56.0],
    )
    df.index = [10, 10, 20, 20]
    original = df.copy(deep=True)

    result = processor.add_technical_indicator(df, ["close_2_sma"])

    pdt.assert_frame_equal(df, original)
    assert str(result["timestamp"].dtype) == str(original["timestamp"].dtype)
    np.testing.assert_allclose(
        result["close_2_sma"].to_numpy(),
        [50.0, 51.0, 53.0, 55.0],
    )
