from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from finrl.meta.data_processors.processor_yahoofinance import YahooFinanceProcessor


def _download(ticker, start, end, interval, **kwargs):
    dates = pd.date_range(start, end, inclusive="left", freq="B", name="Date")
    return pd.DataFrame(
        1.0,
        index=dates,
        columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"],
    )


@pytest.mark.parametrize("interval", ["1d", "1D"])
def test_daily_download_requests_the_whole_range_per_ticker(interval):
    start = pd.Timestamp("2025-03-07", tz="America/New_York")
    end = pd.Timestamp("2025-03-10", tz="America/New_York")
    with patch("yfinance.download", side_effect=_download) as download:
        result = YahooFinanceProcessor().download_data(["A", "B"], start, end, interval)

    assert [call.args[0] for call in download.call_args_list] == ["A", "B"]
    for call in download.call_args_list:
        assert call.kwargs["interval"] == "1d"
        assert call.kwargs["start"] == start
        assert call.kwargs["end"] == pd.Timestamp("2025-03-11", tz="America/New_York")
    assert result["timestamp"].tolist() == [start, end, start, end]
    assert result["tic"].tolist() == ["A", "A", "B", "B"]


def test_single_day_is_included():
    with patch("yfinance.download", side_effect=_download) as download:
        result = YahooFinanceProcessor().download_data(
            ["A"], "2025-03-10", "2025-03-10", "1d"
        )

    download.assert_called_once()
    assert download.call_args.kwargs["end"] == pd.Timestamp("2025-03-11")
    assert result["timestamp"].tolist() == [pd.Timestamp("2025-03-10")]


def test_minute_download_keeps_one_day_requests():
    with patch("yfinance.download", side_effect=_download) as download:
        YahooFinanceProcessor().download_data(["A"], "2025-03-10", "2025-03-11", "1Min")

    assert [call.kwargs["start"] for call in download.call_args_list] == [
        pd.Timestamp("2025-03-10"),
        pd.Timestamp("2025-03-11"),
    ]
    for call in download.call_args_list:
        assert call.kwargs["interval"] == "1m"
        assert call.kwargs["end"] - call.kwargs["start"] == pd.Timedelta(days=1)
