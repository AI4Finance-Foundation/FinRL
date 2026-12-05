from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from finrl.meta.data_processor import DataProcessor
from finrl.meta.data_processors.processor_polygon import parse_time_interval
from finrl.meta.data_processors.processor_polygon import PolygonProcessor

API_KEY = "test-polygon-key"
DAY_MS = 86_400_000
# 2024-01-02 00:00 America/New_York, as Polygon reports daily bars.
JAN_2_MS = 1_704_171_600_000


def bar(day, close, volume=100.0):
    return {
        "t": JAN_2_MS + day * DAY_MS,
        "o": close - 1,
        "h": close + 1,
        "l": close - 2,
        "c": close,
        "v": volume,
    }


class FakeRouter:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []
        self.raw_calls = []

    def call_data_api(self, endpoint, params):
        self.calls.append((endpoint, params))
        return SimpleNamespace(data=self.pages[params["stocksTicker"]][0])

    def data_api_request(self, vendor, method, path, query=None):
        self.raw_calls.append((vendor, method, path, query))
        ticker = path.split("/")[4]
        return SimpleNamespace(data=self.pages[ticker][1])


@pytest.mark.parametrize(
    "interval, expected",
    [
        ("1D", (1, "day")),
        ("1d", (1, "day")),
        ("5Min", (5, "minute")),
        ("1m", (1, "minute")),
        ("1H", (1, "hour")),
        ("1W", (1, "week")),
    ],
)
def test_parse_time_interval(interval, expected):
    assert parse_time_interval(interval) == expected


def test_parse_time_interval_rejects_unknown():
    with pytest.raises(ValueError):
        parse_time_interval("1Y")


def test_download_data_calls_aggregates_and_follows_pages():
    next_url = (
        "https://api.polygon.io/v2/aggs/ticker/AAPL/range/1/day/"
        "1704171600000/1704430800000?cursor=abc&limit=50000&apiKey=hidden"
    )
    router = FakeRouter(
        {
            "AAPL": [
                {"results": [bar(0, 185.0), bar(1, 184.0)], "next_url": next_url},
                {"results": [bar(2, 182.0)]},
            ],
            "MSFT": [{"results": [bar(0, 370.0), bar(2, 368.0)]}, None],
        }
    )
    processor = PolygonProcessor(api_key=API_KEY, router=router)

    df = processor.download_data(["AAPL", "MSFT"], "2024-01-02", "2024-01-04", "1D")

    endpoint, params = router.calls[0]
    assert endpoint == "polygon.stocks.aggregates"
    assert params == {
        "stocksTicker": "AAPL",
        "multiplier": 1,
        "timespan": "day",
        "from": "2024-01-02",
        "to": "2024-01-04",
        "adjusted": "true",
        "sort": "asc",
        "limit": 50000,
    }
    assert router.raw_calls == [
        (
            "polygon",
            "GET",
            "/v2/aggs/ticker/AAPL/range/1/day/1704171600000/1704430800000",
            [("cursor", "abc"), ("limit", "50000")],
        )
    ]
    assert list(df.columns) == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tic",
    ]
    assert df[df.tic == "AAPL"]["close"].tolist() == [185.0, 184.0, 182.0]
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-01-02")


def test_clean_data_aligns_tickers_and_fills_gaps():
    router = FakeRouter(
        {
            "AAPL": [{"results": [bar(0, 185.0), bar(1, 184.0), bar(2, 182.0)]}],
            "MSFT": [{"results": [bar(0, 370.0), bar(2, 368.0)]}],
        }
    )
    processor = PolygonProcessor(api_key=API_KEY, router=router)
    raw = processor.download_data(["AAPL", "MSFT"], "2024-01-02", "2024-01-04", "1D")

    clean = processor.clean_data(raw)

    msft = clean[clean.tic == "MSFT"].reset_index(drop=True)
    assert len(clean) == 6
    assert msft["close"].tolist() == [370.0, 370.0, 368.0]
    assert msft.loc[1, ["open", "high", "low", "volume"]].tolist() == [
        370.0,
        370.0,
        370.0,
        0.0,
    ]


def test_pipeline_produces_arrays():
    results = [bar(day, 100.0 + day % 7 + day * 0.1) for day in range(40)]
    router = FakeRouter(
        {
            "AAPL": [{"results": results}],
            "MSFT": [{"results": [dict(b, c=b["c"] * 2) for b in results]}],
        }
    )
    processor = PolygonProcessor(api_key=API_KEY, router=router)
    df = processor.download_data(["AAPL", "MSFT"], "2024-01-02", "2024-02-10", "1D")
    df = processor.clean_data(df)
    df = processor.add_technical_indicator(df, ["macd", "rsi_30"])
    df = processor.add_turbulence(df, time_period=10)

    price, tech, turbulence = processor.df_to_array(df, ["macd", "rsi_30"], False)

    assert price.shape == (40, 2)
    assert tech.shape == (40, 4)
    assert turbulence.shape == (40,)
    assert (turbulence[:10] == 0).all()


def test_data_processor_selects_polygon():
    dp = DataProcessor("polygon", API_KEY=API_KEY, adjusted=False)

    assert isinstance(dp.processor, PolygonProcessor)
    assert dp.processor.api_key == API_KEY
    assert dp.processor.adjusted is False


def test_missing_key_raises(monkeypatch):
    pytest.importorskip("web_router")
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)

    with pytest.raises(ValueError, match="POLYGON_API_KEY"):
        PolygonProcessor().router
