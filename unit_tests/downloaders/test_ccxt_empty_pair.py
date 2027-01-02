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


def test_data_fetch_succeeds_when_last_pair_returns_no_bars(capsys):
    engineer = CCXTEngineer()

    def fake_fetch(symbol, timeframe, since, limit):
        if symbol == "ETH/USDT":
            return []
        return [
            [
                START_MS + i * HOUR_MS,
                100.0 + i,
                101.0 + i,
                99.0 + i,
                100.0 + i,
                10.0,
            ]
            for i in range(3)
        ]

    engineer.binance.fetch_ohlcv = fake_fetch
    dataset = engineer.data_fetch(
        START, END, pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.shape == (3, 10)
    assert list(dataset.index) == [
        np.datetime64("2024-01-01T00:00:00.000000"),
        np.datetime64("2024-01-01T01:00:00.000000"),
        np.datetime64("2024-01-01T02:00:00.000000"),
    ]
    np.testing.assert_allclose(
        dataset[("BTC/USDT", "close")].to_numpy(), [100.0, 101.0, 102.0]
    )
    assert dataset[("ETH/USDT", "close")].isna().all()
    out = capsys.readouterr().out
    assert "Actual end time: 2024-01-01 02:00:00" in out


def test_data_fetch_succeeds_when_all_pairs_return_no_bars(capsys):
    engineer = CCXTEngineer()
    engineer.binance.fetch_ohlcv = lambda symbol, timeframe, since, limit: []

    dataset = engineer.data_fetch(
        START, END, pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.empty
    assert list(dataset.columns) == [
        ("BTC/USDT", "open"),
        ("BTC/USDT", "high"),
        ("BTC/USDT", "low"),
        ("BTC/USDT", "close"),
        ("BTC/USDT", "volume"),
        ("ETH/USDT", "open"),
        ("ETH/USDT", "high"),
        ("ETH/USDT", "low"),
        ("ETH/USDT", "close"),
        ("ETH/USDT", "volume"),
    ]
    out = capsys.readouterr().out
    assert "Actual end time: None" in out


def test_data_fetch_succeeds_with_empty_pair_list(capsys):
    engineer = CCXTEngineer()

    dataset = engineer.data_fetch(START, END, pair_list=[], period="1h")

    assert dataset.empty
    assert len(dataset.columns) == 0
    assert isinstance(dataset.index, pd.Index)
    out = capsys.readouterr().out
    assert "Actual end time: None" in out


def test_data_fetch_reports_overall_latest_timestamp_across_pairs(capsys):
    engineer = CCXTEngineer()

    def fake_fetch(symbol, timeframe, since, limit):
        hours = [2, 3] if symbol == "BTC/USDT" else [0, 1]
        base = 100.0 if symbol == "BTC/USDT" else 200.0
        return [
            [
                START_MS + h * HOUR_MS,
                base + h,
                base + h + 1,
                base + h - 1,
                base + h,
                1.0,
            ]
            for h in hours
        ]

    engineer.binance.fetch_ohlcv = fake_fetch
    dataset = engineer.data_fetch(
        START, END, pair_list=["BTC/USDT", "ETH/USDT"], period="1h"
    )

    assert dataset.shape == (4, 10)
    out = capsys.readouterr().out
    assert "Actual end time: 2024-01-01 03:00:00" in out
