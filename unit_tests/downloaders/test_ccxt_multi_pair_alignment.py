from __future__ import annotations

import calendar
from datetime import datetime

import numpy as np
import pandas as pd

from finrl.meta.data_processors.processor_ccxt import CCXTEngineer

START = "20240101 00:00:00"
END = "20240101 05:00:00"
START_MS = (
    calendar.timegm(datetime.strptime(START, "%Y%m%d %H:%M:%S").utctimetuple()) * 1000
)
HOUR_MS = 3_600_000


def _make_fetch(bars_by_symbol):
    def fake_fetch(symbol, timeframe, since, limit):
        rows = []
        base = 100.0 if symbol == "BTC/USDT" else 200.0
        for offset in bars_by_symbol.get(symbol, []):
            ts = START_MS + offset * HOUR_MS
            if since <= ts < since + limit * HOUR_MS:
                price = base + offset
                rows.append([ts, price, price + 1.0, price - 1.0, price, 1000.0])
        return rows

    return fake_fetch


def test_data_fetch_aligns_pairs_with_different_bar_counts():
    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = _make_fetch(
        {"BTC/USDT": [0, 1, 2, 3], "ETH/USDT": [1, 2, 3]}
    )

    dataset = engineer.data_fetch(
        START, END, pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.shape == (4, 10)
    assert dataset.index.is_monotonic_increasing
    np.testing.assert_allclose(
        dataset[("BTC/USDT", "close")].to_numpy(), [100.0, 101.0, 102.0, 103.0]
    )
    assert np.isnan(dataset[("ETH/USDT", "close")].iloc[0])
    np.testing.assert_allclose(
        dataset[("ETH/USDT", "close")].iloc[1:].to_numpy(), [201.0, 202.0, 203.0]
    )


def test_data_fetch_aligns_pairs_by_timestamp_when_gap_shifts_bars():
    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = _make_fetch(
        {"BTC/USDT": [0, 1, 2, 3], "ETH/USDT": [0, 2, 3, 4]}
    )

    dataset = engineer.data_fetch(
        START, END, pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.shape == (5, 10)
    assert dataset.index.is_monotonic_increasing
    np.testing.assert_allclose(
        dataset[("BTC/USDT", "close")].iloc[:4].to_numpy(),
        [100.0, 101.0, 102.0, 103.0],
    )
    assert np.isnan(dataset[("BTC/USDT", "close")].iloc[4])
    assert dataset[("ETH/USDT", "close")].iloc[0] == 200.0
    assert np.isnan(dataset[("ETH/USDT", "close")].iloc[1])
    np.testing.assert_allclose(
        dataset[("ETH/USDT", "close")].iloc[2:].to_numpy(), [202.0, 203.0, 204.0]
    )


def test_data_fetch_single_pair_preserves_values_and_columns():
    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = _make_fetch({"BTC/USDT": [0, 1, 2]})

    dataset = engineer.data_fetch(START, END, pair_list=["BTC/USDT"], period="1h")

    assert list(dataset.columns) == [
        ("BTC/USDT", "open"),
        ("BTC/USDT", "high"),
        ("BTC/USDT", "low"),
        ("BTC/USDT", "close"),
        ("BTC/USDT", "volume"),
    ]
    np.testing.assert_allclose(
        dataset[("BTC/USDT", "close")].to_numpy(), [100.0, 101.0, 102.0]
    )
    assert (dataset.index[-1] - dataset.index[0]) == pd.Timedelta(hours=2)


def test_data_fetch_keeps_one_bar_when_daily_requests_overlap():
    engineer = CCXTEngineer()

    def fake_fetch(symbol, timeframe, since, limit):
        # Like Binance, return the next `limit` bars after `since`. ETH misses hour 5,
        # so its first request reaches into the second day.
        base = 100.0 if symbol == "BTC/USDT" else 200.0
        hours = [h for h in range(48) if symbol == "BTC/USDT" or h != 5]
        rows = [[START_MS + h * HOUR_MS, *[base + h] * 4, 1.0] for h in hours]
        return [row for row in rows if row[0] >= since][:limit]

    engineer.binance.fetch_ohlcv = fake_fetch
    dataset = engineer.data_fetch(
        START, "20240103 00:00:00", pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.index.is_unique
    assert len(dataset) == 48
    eth = dataset[("ETH/USDT", "close")]
    assert np.isnan(eth.iloc[5])
    np.testing.assert_allclose(eth.iloc[23:26].to_numpy(), [223.0, 224.0, 225.0])
