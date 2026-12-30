from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd

from finrl.applications.stock_trading import stock_trading_rolling_window as rolling


def test_rolling_actions_keep_traded_tickers_and_dates(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    dates = pd.bdate_range("2025-01-06", periods=7).strftime("%Y-%m-%d")
    bars = pd.MultiIndex.from_product(
        [dates, ["AAPL", "MSFT", "^VIX", "^DJI"]], names=["date", "tic"]
    ).to_frame(index=False)
    bars["close"] = 10.0
    monkeypatch.setattr(rolling, "DOW_30_TICKER", ["MSFT", "IBM", "AAPL"])
    monkeypatch.setattr(rolling, "INDICATORS", [])
    monkeypatch.setattr(
        rolling.YahooDownloader,
        "fetch_data",
        lambda self: bars[bars.tic.isin(self.ticker_list)],
    )
    model = Mock()
    model.learn.return_value = model
    model.predict.return_value = np.array([[0.25, 0.5]]), None
    monkeypatch.setattr(rolling.DRLAgent, "get_model", Mock(return_value=model))
    monkeypatch.setattr(rolling, "configure", Mock())
    monkeypatch.setattr(rolling, "backtest_stats", Mock())
    monkeypatch.setattr(rolling, "plot_return", Mock())

    rolling.stock_trading_rolling_window(
        dates[0], dates[2], dates[2], dates[6], rolling_window_length=2
    )

    expected = pd.DataFrame(
        {"date": [dates[2], dates[4]], "AAPL": [25, 25], "MSFT": [50, 50]}
    )
    for strategy in ("a2c", "ddpg", "ppo", "sac", "td3"):
        actions = pd.read_csv(f"actions_{strategy}.csv")
        pd.testing.assert_frame_equal(actions, expected)
