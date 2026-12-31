from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from finrl.meta.preprocessor.yahoodownloader import YahooDownloader


def test_fetch_data_drops_rows_with_missing_dates():
    frame = pd.DataFrame(
        {
            "Open": [10.0, 20.0],
            "High": [11.0, 21.0],
            "Low": [9.0, 19.0],
            "Close": [10.0, 20.0],
            "Adj Close": [10.0, 20.0],
            "Volume": [100, 200],
        },
        index=pd.DatetimeIndex(["2024-01-02", pd.NaT], name="Date"),
    )
    with patch(
        "finrl.meta.preprocessor.yahoodownloader.yf.download", return_value=frame
    ):
        data = YahooDownloader("2024-01-01", "2024-01-03", ["AAPL"]).fetch_data()

    assert data["date"].tolist() == ["2024-01-02"]
    assert data["close"].tolist() == [10.0]
