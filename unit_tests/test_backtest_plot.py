from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from finrl.plot import backtest_plot

CLOSES = {
    "2026-12-22": 100.0,
    "2026-12-23": 110.0,
    "2026-12-24": 99.0,
    "2026-12-28": 120.0,
}


def benchmark_returns(account_dates, **kwargs):
    """The benchmark that backtest_plot gives to pyfolio.

    Runs against a yf.download that, like the real one, excludes end.
    """

    def download(ticker, start, end, **_):
        assert ticker == "^DJI"
        index = pd.to_datetime(list(CLOSES)).rename("Date")
        closes = list(CLOSES.values())
        columns = ["Open", "High", "Low", "Close", "Adj Close"]
        frame = pd.DataFrame({column: closes for column in columns}, index=index)
        frame["Volume"] = 0
        return frame[(index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))]

    account = pd.DataFrame({"date": account_dates, "account_value": 1000.0})
    with patch(
        "finrl.meta.preprocessor.yahoodownloader.yf.download", side_effect=download
    ), patch("finrl.plot.pyfolio.create_full_tear_sheet") as tear_sheet:
        backtest_plot(account, baseline_start=account_dates[0], **kwargs)
    returns = tear_sheet.call_args[1]["benchmark_rets"]
    assert returns.index.strftime("%Y-%m-%d").tolist() == account_dates
    return returns.tolist()[1:]


def test_benchmark_has_a_return_on_the_last_day():
    dates = ["2026-12-22", "2026-12-23", "2026-12-24"]
    returns = benchmark_returns(dates, baseline_end=dates[-1])
    assert returns == pytest.approx([0.1, -0.1])


def test_later_end_does_not_add_days():
    dates = ["2026-12-22", "2026-12-23", "2026-12-24"]
    returns = benchmark_returns(dates, baseline_end="2026-12-28")
    assert returns == pytest.approx([0.1, -0.1])
