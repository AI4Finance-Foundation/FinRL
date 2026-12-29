from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.data_processors.func import calc_train_trade_data
from finrl.meta.data_processors.func import calc_train_trade_starts_ends_if_rolling


@pytest.mark.parametrize("window", [1, 2, 5, 8])
def test_rolling_windows_cover_each_date_once_and_keep_prior_history(window):
    dates = pd.bdate_range("2025-01-29", periods=8).strftime("%Y-%m-%d").tolist()
    data = pd.DataFrame({"date": dates, "value": range(8)})
    train, test = data.iloc[:3], data.iloc[3:]
    bounds = calc_train_trade_starts_ends_if_rolling(
        train["date"].unique(), test["date"].unique(), window
    )

    seen = []
    for i in range(len(bounds[0])):
        history, held_out = calc_train_trade_data(i, *bounds, train, test, "date")
        start = i * window
        assert history["date"].tolist() == dates[start : start + 3]
        assert history.index.tolist() == [0, 1, 2]
        assert held_out["date"].tolist() == dates[start + 3 : start + 3 + window]
        assert history["date"].max() < held_out["date"].min()
        seen.extend(held_out["date"])
    assert seen == dates[3:]


def test_rolling_windows_preserve_multiple_rows_per_timestamp():
    dates = pd.date_range("2024-12-30", periods=4)
    data = pd.DataFrame({"day": dates.repeat(2), "tic": ["A", "B"] * 4})
    bounds = calc_train_trade_starts_ends_if_rolling(dates[:2], dates[2:], 1)
    history, held_out = calc_train_trade_data(
        1, *bounds, data.iloc[:4], data.iloc[4:], "day"
    )
    assert history["day"].tolist() == dates[1:3].repeat(2).tolist()
    assert history.index.tolist() == [0, 0, 1, 1]
    assert held_out["day"].tolist() == [dates[-1], dates[-1]]
    assert held_out.index.tolist() == [0, 0]


def test_rolling_windows_keep_intraday_string_boundaries():
    dates = ["2025-01-02 16:00:00", "2025-01-03 09:00:00", "2025-01-03 09:30:00"]
    data = pd.DataFrame({"date": dates})
    bounds = calc_train_trade_starts_ends_if_rolling(dates[:1], dates[1:], 1)
    assert bounds[3][0] == dates[-1]
    assert bounds[3][-1] > dates[-1]

    for i in range(2):
        history, held_out = calc_train_trade_data(
            i, *bounds, data.iloc[:1], data.iloc[1:], "date"
        )
        assert history["date"].tolist() == [dates[i]]
        assert held_out["date"].tolist() == [dates[i + 1]]
