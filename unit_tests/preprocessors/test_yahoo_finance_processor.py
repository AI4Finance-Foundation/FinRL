from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from finrl.meta.data_processors.processor_yahoofinance import YahooFinanceProcessor


class TestYahooFinanceProcessor(unittest.TestCase):
    def test_sparse_bars_keep_pre_listing_prices_and_indicators_unavailable(self):
        dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        data = pd.DataFrame(
            [
                (dates[3], "ZZZ", 20.0, 23.0, 21.0, 33.0),
                (dates[2], "AAA", 100.0, 103.0, 101.0, 32.0),
                (dates[0], "ZZZ", 10.0, 13.0, 11.0, 30.0),
                (dates[1], "ZZZ", 11.0, 14.0, 12.0, 31.0),
            ],
            columns=["date", "tic", "close", "second", "first", "turbulence"],
        )
        future = data.copy()
        future.loc[future["tic"] == "AAA", ["close", "second", "first"]] += 500

        processor = YahooFinanceProcessor()
        actual = processor.df_to_array(data, ["second", "first"], if_vix=False)
        changed = processor.df_to_array(future, ["second", "first"], if_vix=False)

        for original, changed_future in zip(actual, changed):
            assert_array_equal(original[:2], changed_future[:2])
        prices, indicators, turbulence = actual
        assert_array_equal(prices, [[0, 10], [0, 11], [100, 11], [100, 20]])
        assert_array_equal(
            indicators,
            [[0, 0, 13, 11], [0, 0, 14, 12], [103, 101, 14, 12], [103, 101, 23, 21]],
        )
        assert_array_equal(turbulence, [30, 31, 32, 33])

    def test_cleaned_bars_build_causal_training_inputs(self):
        dates = pd.date_range("2026-01-05", periods=4, tz="America/New_York")
        raw_bars = pd.DataFrame(
            [
                (dates[0], "ZZZ", 20.0, 20.0, 20.0, 20.0, 2.0),
                (dates[2], "AAA", 100.0, 100.0, 100.0, 100.0, 4.0),
                (dates[3], "ZZZ", 20.0, 20.0, 20.0, 20.0, 3.0),
            ],
            columns=["timestamp", "tic", "open", "high", "low", "close", "volume"],
        )
        processor = YahooFinanceProcessor()
        processor.start = "2026-01-05"
        processor.end = "2026-01-08"
        processor.time_interval = "1d"

        with patch.object(
            processor, "get_trading_days", return_value=dates.strftime("%Y-%m-%d")
        ):
            bars = processor.clean_data(raw_bars)
        assert_array_equal(bars.loc[bars["tic"] == "AAA", "close"], [0, 0, 100, 100])
        indicators = processor.add_technical_indicator(bars, ["close_2_sma"])
        indicators["VIXY"] = 0.0
        prices, features, vix = processor.df_to_array(
            indicators, ["close_2_sma"], if_vix=True
        )
        assert_array_equal(prices, [[0, 20], [0, 20], [100, 20], [100, 20]])
        assert_array_equal(features[:2], [[0, 20], [0, 20]])
        assert_array_equal(vix, [0, 0, 0, 0])
        self.assertTrue(features.flags.writeable)

    def test_turbulence_uses_only_assets_with_observed_returns(self):
        processor = YahooFinanceProcessor()
        processor.start = "2026-02-02"
        processor.end = "2026-02-19"
        processor.time_interval = "1d"
        dates = pd.DatetimeIndex(
            processor.get_trading_days(processor.start, processor.end),
            tz="America/New_York",
        )[:12]
        symbols = {
            "ZZZ": (0, [100, 101, 99, 103, 104, 100, 107, 103, 110, 101, 111, 108]),
            "AAA": (5, [20, 22, 21, 23, 22, 24, 23]),
            "BBB": (5, [30, 31, 29, 31, 33, 32, 30]),
        }
        bars = pd.DataFrame(
            [
                (timestamp, ticker, close, close, close, close, 1.0)
                for ticker, (start, closes) in symbols.items()
                for timestamp, close in zip(dates[start:], closes)
            ],
            columns=["timestamp", "tic", "open", "high", "low", "close", "volume"],
        )
        complete = processor.clean_data(bars)
        all_assets = processor.add_turbulence(complete, time_period=3)
        continuous = processor.add_turbulence(
            complete[complete["tic"] == "ZZZ"], time_period=3
        )
        _, _, actual = processor.df_to_array(all_assets, [], if_vix=False)
        _, _, control = processor.df_to_array(continuous, [], if_vix=False)

        self.assertTrue(np.isfinite(actual).all())
        assert_allclose(actual[:9], control[:9])
        self.assertGreater(actual[8], 0.0)
        self.assertFalse(np.allclose(actual[9:12], control[9:12]))
