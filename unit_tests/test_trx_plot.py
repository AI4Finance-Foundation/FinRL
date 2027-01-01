from __future__ import annotations

import datetime
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from finrl.plot import trx_plot


def _run_trx_plot(df_trade, df_actions, ticker_list):
    captured = []

    def capture(*_args, **_kwargs):
        ax = plt.gca()
        price_line = ax.lines[0]
        buy_line = ax.lines[1]
        sell_line = ax.lines[2]
        y = [None if pd.isna(v) else float(v) for v in price_line.get_ydata()]
        buy_mask = np.asarray(buy_line.get_markevery(), dtype=bool)
        sell_mask = np.asarray(sell_line.get_markevery(), dtype=bool)
        captured.append(
            {
                "x": list(price_line.get_xdata()),
                "y": y,
                "buy_y": [y[i] for i, flag in enumerate(buy_mask) if flag],
                "sell_y": [y[i] for i, flag in enumerate(sell_mask) if flag],
            }
        )

    try:
        with patch("matplotlib.pyplot.show", side_effect=capture):
            trx_plot(df_trade, df_actions, ticker_list)
    finally:
        plt.close("all")
    return captured


def _sample_frames():
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    df_actions = pd.DataFrame(
        {
            "date": dates,
            "transactions": [[0, -5], [10, 0], [0, 8], [3, -1]],
        }
    )
    df_trade = pd.DataFrame(
        {
            "date": dates * 2,
            "tic": ["AAPL"] * 4 + ["MSFT"] * 4,
            "close": [
                200.0,
                201.0,
                202.0,
                203.0,
                300.0,
                305.0,
                310.0,
                315.0,
            ],
        }
    )
    return df_trade, df_actions


def test_trx_plot_aligns_missing_date_without_shifting():
    df_trade, df_actions = _sample_frames()
    df_trade = df_trade[
        ~((df_trade["tic"] == "AAPL") & (df_trade["date"] == "2024-01-03"))
    ].reset_index(drop=True)
    trade_before = df_trade.copy()
    actions_before = df_actions.copy()

    plots = _run_trx_plot(df_trade, df_actions, ["AAPL", "MSFT"])

    assert plots[0]["x"] == df_actions["date"].tolist()
    assert plots[0]["y"] == [200.0, None, 202.0, 203.0]
    assert plots[0]["buy_y"] == [None, 203.0]
    assert plots[0]["sell_y"] == []
    assert plots[1]["y"] == [300.0, 305.0, 310.0, 315.0]
    pd.testing.assert_frame_equal(df_trade, trade_before)
    pd.testing.assert_frame_equal(df_actions, actions_before)


def test_trx_plot_aligns_reversed_trade_rows_by_date():
    df_trade, df_actions = _sample_frames()
    df_trade = df_trade.iloc[::-1].reset_index(drop=True)

    plots = _run_trx_plot(df_trade, df_actions, ["AAPL", "MSFT"])

    assert plots[0]["y"] == [200.0, 201.0, 202.0, 203.0]
    assert plots[0]["buy_y"] == [201.0, 203.0]
    assert plots[0]["sell_y"] == []
    assert plots[1]["y"] == [300.0, 305.0, 310.0, 315.0]
    assert plots[1]["buy_y"] == [310.0]
    assert plots[1]["sell_y"] == [300.0, 315.0]


@pytest.mark.parametrize(
    "trade_dates",
    [
        pd.date_range("2024-01-02", periods=4, tz="Asia/Shanghai"),
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
        [
            datetime.date(2024, 1, 2),
            datetime.date(2024, 1, 3),
            datetime.date(2024, 1, 4),
            datetime.date(2024, 1, 5),
        ],
    ],
)
def test_trx_plot_matches_datetime_trade_dates_with_string_action_dates(trade_dates):
    df_trade, df_actions = _sample_frames()
    df_trade = df_trade.copy()
    df_trade["date"] = list(trade_dates) * 2

    plots = _run_trx_plot(df_trade, df_actions, ["AAPL", "MSFT"])

    assert plots[0]["x"] == df_actions["date"].tolist()
    assert plots[0]["y"] == [200.0, 201.0, 202.0, 203.0]
    assert plots[1]["y"] == [300.0, 305.0, 310.0, 315.0]


def test_trx_plot_repeated_quote_keeps_last_close():
    trade, actions = _sample_frames()
    revised = trade.iloc[[1]].assign(close=209.0)
    trade = pd.concat([trade, revised], ignore_index=True)
    actions["date"] = pd.to_datetime(actions["date"]).dt.tz_localize("US/Eastern")

    plots = _run_trx_plot(trade, actions, ["AAPL", "MSFT"])

    assert plots[0]["buy_y"] == [209.0, 203.0]
    assert plots[1]["sell_y"] == [300.0, 315.0]


@pytest.mark.parametrize("action_tz", ["UTC", "US/Eastern"])
def test_trx_plot_aligns_aware_dates_by_instant_across_dst(action_tz):
    trade, actions = _sample_frames()
    dates = pd.date_range("2024-11-03 00:00", periods=4, freq="h", tz="US/Eastern")
    actions["date"] = dates.tz_convert(action_tz)
    trade["date"] = list(dates) * 2

    plots = _run_trx_plot(trade.iloc[::-1], actions, ["AAPL", "MSFT"])

    assert plots[0]["y"] == [200.0, 201.0, 202.0, 203.0]
    assert plots[1]["y"] == [300.0, 305.0, 310.0, 315.0]
