from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from finrl.meta.preprocessor.yahoodownloader import YahooDownloader


@pytest.fixture(scope="session")
def ticker_list():
    return ["AAPL", "GOOG"]


def test_download(ticker_list):
    df = YahooDownloader(
        start_date="2019-01-01", end_date="2019-02-01", ticker_list=ticker_list
    ).fetch_data()
    assert isinstance(df, pd.DataFrame)


def test_download_does_not_pass_removed_proxy_keyword():
    frame = pd.DataFrame(
        {
            "Open": [1.0],
            "High": [1.0],
            "Low": [1.0],
            "Close": [1.0],
            "Adj Close": [1.0],
            "Volume": [100],
        },
        index=pd.to_datetime(["2019-01-01"]).rename("Date"),
    )
    with patch(
        "finrl.meta.preprocessor.yahoodownloader.yf.download",
        return_value=frame,
    ) as download:
        YahooDownloader(
            start_date="2019-01-01",
            end_date="2019-01-02",
            ticker_list=["AAPL"],
        ).fetch_data()

    assert "proxy" not in download.call_args.kwargs
