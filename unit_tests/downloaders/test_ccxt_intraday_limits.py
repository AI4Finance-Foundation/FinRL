from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.data_processors.processor_ccxt import CCXTEngineer


@pytest.mark.parametrize(
    "period, step_ms, expected_limit",
    [
        ("3m", 180_000, 480),
        ("15m", 900_000, 96),
        ("30m", 1_800_000, 48),
        ("2h", 7_200_000, 12),
        ("4h", 14_400_000, 6),
        ("6h", 21_600_000, 4),
        ("8h", 28_800_000, 3),
        ("12h", 43_200_000, 2),
    ],
)
def test_data_fetch_matches_one_day_limit_for_binance_intraday_intervals(
    period, step_ms, expected_limit
):
    calls = []

    def fake_fetch_ohlcv(symbol, timeframe, since, limit):
        calls.append((symbol, timeframe, since, limit))
        return [
            [since + i * step_ms, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 1000.0]
            for i in range(limit)
        ]

    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = fake_fetch_ohlcv

    dataset = engineer.data_fetch(
        "20240101 00:00:00",
        "20240103 00:00:00",
        pair_list=["BTC/USDT"],
        period=period,
    )

    expected_rows = expected_limit * 2
    assert [limit for _, _, _, limit in calls] == [expected_limit, expected_limit]
    assert len(dataset) == expected_rows
    assert dataset.index.is_unique
    assert dataset.index.is_monotonic_increasing
    assert dataset.index[-1] - dataset.index[0] == pd.Timedelta(
        milliseconds=48 * 3_600_000 - step_ms
    )
    assert dataset[("BTC/USDT", "close")].iloc[0] == 100.5
    assert dataset[("BTC/USDT", "close")].iloc[-1] == 100.5 + expected_limit - 1


def test_data_fetch_15m_indicators_do_not_see_duplicate_bars():
    step_ms = 900_000
    start_ms = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC

    def fake_fetch_ohlcv(symbol, timeframe, since, limit):
        rows = []
        for i in range(limit):
            ts = since + i * step_ms
            price = 100.0 + (ts - start_ms) // step_ms
            rows.append([ts, price, price + 1.0, price - 1.0, price, 1000.0])
        return rows

    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = fake_fetch_ohlcv

    dataset = engineer.data_fetch(
        "20240101 00:00:00",
        "20240103 00:00:00",
        pair_list=["BTC/USDT"],
        period="15m",
    )
    with_indicators = engineer.add_technical_indicators(
        dataset, ["BTC/USDT"], ["close_2_sma"]
    )

    assert len(with_indicators) == 192
    assert with_indicators.index.is_unique
    # For a linear series close[k] = 100 + k, close_2_sma[k] = 100 + k - 0.5
    assert with_indicators[("BTC/USDT", "close_2_sma")].iloc[1] == 100.5
    assert with_indicators[("BTC/USDT", "close_2_sma")].iloc[96] == 195.5
    assert with_indicators[("BTC/USDT", "close_2_sma")].iloc[-1] == 290.5
