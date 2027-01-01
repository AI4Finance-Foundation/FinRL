from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.data_processors.processor_ccxt import CCXTEngineer


def _make_ohlcv(pair_list: list[str], periods: int = 5) -> pd.DataFrame:
    times = pd.date_range("2024-01-01 00:00:00", periods=periods, freq="h")
    data = {}
    for idx, pair in enumerate(pair_list):
        base = 100.0 * (idx + 1)
        closes = [base + float(i) for i in range(periods)]
        data[(pair, "open")] = closes
        data[(pair, "high")] = [c + 1.0 for c in closes]
        data[(pair, "low")] = [c - 1.0 for c in closes]
        data[(pair, "close")] = closes
        data[(pair, "volume")] = [10.0] * periods
    columns = pd.MultiIndex.from_product(
        [pair_list, ["open", "high", "low", "close", "volume"]]
    )
    return pd.DataFrame(data, index=times, columns=columns)


@pytest.mark.parametrize("order", [[4, 3, 2, 1, 0], [3, 0, 4, 1, 2]])
def test_add_technical_indicators_aligns_unsorted_bars_with_timestamps(order):
    engineer = CCXTEngineer()
    pairs = ["BTC/USDT", "ETH/USDT"]
    indicators = ["close_2_sma", "close_3_sma"]
    df = _make_ohlcv(pairs, periods=5)

    expected = engineer.add_technical_indicators(df, pairs, indicators)
    unsorted = df.iloc[order].copy()
    snapshot = unsorted.copy()

    result = engineer.add_technical_indicators(unsorted, pairs, indicators)

    pd.testing.assert_frame_equal(unsorted, snapshot)
    assert result.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(result, expected, check_freq=False)

    prices, tech, dates = engineer.df_to_ary(result, pairs, indicators)
    assert list(dates) == list(expected.index.values)
    np.testing.assert_allclose(prices[:, 0], [100.0, 101.0, 102.0, 103.0, 104.0])
    np.testing.assert_allclose(prices[:, 1], [200.0, 201.0, 202.0, 203.0, 204.0])
    np.testing.assert_allclose(tech[:, 0], [100.0, 100.5, 101.5, 102.5, 103.5])
    np.testing.assert_allclose(tech[:, 1], [100.0, 100.5, 101.0, 102.0, 103.0])
    np.testing.assert_allclose(tech[:, 2], [200.0, 200.5, 201.5, 202.5, 203.5])
    np.testing.assert_allclose(tech[:, 3], [200.0, 200.5, 201.0, 202.0, 203.0])


@pytest.mark.parametrize("index_name", ["time", "timestamp", "date", "open"])
def test_add_technical_indicators_preserves_named_index(index_name):
    engineer = CCXTEngineer()
    pairs = ["BTC/USDT", "ETH/USDT"]
    df = _make_ohlcv(pairs, periods=5)
    df.index.name = index_name

    expected = engineer.add_technical_indicators(
        df.rename_axis(None), pairs, ["close_2_sma"]
    )
    reversed_named = df.iloc[::-1]

    result = engineer.add_technical_indicators(reversed_named, pairs, ["close_2_sma"])

    assert result.index.name == index_name
    assert result.index.is_monotonic_increasing
    pd.testing.assert_index_equal(result.index, reversed_named.sort_index().index)
    pd.testing.assert_frame_equal(
        result, expected.rename_axis(index_name), check_names=True
    )


def test_add_technical_indicators_handles_nans_on_unsorted_named_index():
    engineer = CCXTEngineer()
    pairs = ["BTC/USDT", "ETH/USDT"]
    df = _make_ohlcv(pairs, periods=5)
    df.iloc[0, 0] = np.nan
    df.index.name = "time"
    unsorted = df.iloc[[4, 0, 3, 1, 2]]

    result = engineer.add_technical_indicators(unsorted, pairs, ["close_2_sma"])

    assert result.index.name == "time"
    assert list(result.index) == list(df.index[1:])
    np.testing.assert_allclose(
        result[("BTC/USDT", "close_2_sma")].to_numpy(),
        [101.0, 101.5, 102.5, 103.5],
    )
    np.testing.assert_allclose(
        result[("ETH/USDT", "close_2_sma")].to_numpy(),
        [201.0, 201.5, 202.5, 203.5],
    )


def test_df_to_ary_orders_unsorted_input_chronologically():
    engineer = CCXTEngineer()
    pairs = ["BTC/USDT", "ETH/USDT"]
    df = _make_ohlcv(pairs, periods=5)
    df[("BTC/USDT", "close_2_sma")] = [100.0, 100.5, 101.5, 102.5, 103.5]
    df[("ETH/USDT", "close_2_sma")] = [200.0, 200.5, 201.5, 202.5, 203.5]
    reversed_df = df.iloc[::-1]

    prices, tech, dates = engineer.df_to_ary(reversed_df, pairs, ["close_2_sma"])

    assert list(dates) == list(df.index.values)
    np.testing.assert_allclose(prices[:, 0], [100.0, 101.0, 102.0, 103.0, 104.0])
    np.testing.assert_allclose(prices[:, 1], [200.0, 201.0, 202.0, 203.0, 204.0])
    np.testing.assert_allclose(tech[:, 0], [100.0, 100.5, 101.5, 102.5, 103.5])
    np.testing.assert_allclose(tech[:, 1], [200.0, 200.5, 201.5, 202.5, 203.5])


def test_add_technical_indicators_uses_field_names_for_reordered_columns():
    engineer = CCXTEngineer()
    pairs = ["BTC/USDT", "ETH/USDT"]
    bars = _make_ohlcv(pairs).rename_axis("time")
    shuffled = bars.iloc[::-1, ::-1]
    result = engineer.add_technical_indicators(shuffled, pairs, ["close_2_sma"])

    for pair in pairs:
        pd.testing.assert_frame_equal(result[pair][bars[pair].columns], bars[pair])
        np.testing.assert_allclose(
            result[(pair, "close_2_sma")],
            bars[(pair, "close")].rolling(2, min_periods=1).mean(),
        )
