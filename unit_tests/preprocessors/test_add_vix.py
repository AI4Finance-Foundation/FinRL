from __future__ import annotations

import datetime
from unittest.mock import patch

import pandas as pd
import pytest

from finrl.meta.preprocessor.preprocessors import FeatureEngineer


def add_vix(shares, vix_closes):
    """Run add_vix against a yf.download that, like the real one, excludes end."""

    def download(ticker, start, end, **kwargs):
        assert ticker == "^VIX"
        index = pd.to_datetime(list(vix_closes)).rename("Date")
        closes = list(vix_closes.values())
        columns = ["Open", "High", "Low", "Close", "Adj Close"]
        frame = pd.DataFrame({column: closes for column in columns}, index=index)
        frame["Volume"] = 0
        return frame[(index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))]

    with patch(
        "finrl.meta.preprocessor.yahoodownloader.yf.download", side_effect=download
    ):
        return FeatureEngineer().add_vix(shares)


def make_shares(closes_by_ticker):
    return pd.DataFrame(
        [
            {"date": date, "tic": tic, "close": close}
            for tic, closes in closes_by_ticker.items()
            for date, close in closes.items()
        ]
    )


def test_last_day_is_kept():
    shares = make_shares(
        {"AAA": {"2026-12-22": 100.0, "2026-12-23": 110.0, "2026-12-24": 99.0}}
    )
    result = add_vix(
        shares, {"2026-12-22": 15.0, "2026-12-23": 16.0, "2026-12-24": 17.0}
    )

    assert result.columns.tolist() == ["date", "tic", "close", "vix"]
    assert result["date"].tolist() == ["2026-12-22", "2026-12-23", "2026-12-24"]
    assert result["vix"].tolist() == [15.0, 16.0, 17.0]
    buy_and_hold = result["close"].iloc[-1] / result["close"].iloc[0] - 1
    assert buy_and_hold == pytest.approx(-0.01)


def test_last_day_is_the_latest_of_all_tickers():
    # BBB comes last in the frame but stops trading a day before AAA
    shares = make_shares(
        {
            "AAA": {"2026-12-22": 100.0, "2026-12-23": 110.0, "2026-12-24": 99.0},
            "BBB": {"2026-12-22": 50.0, "2026-12-23": 51.0},
        }
    )
    result = add_vix(
        shares, {"2026-12-22": 15.0, "2026-12-23": 16.0, "2026-12-24": 17.0}
    )

    assert list(zip(result["date"], result["tic"], result["vix"])) == [
        ("2026-12-22", "AAA", 15.0),
        ("2026-12-22", "BBB", 15.0),
        ("2026-12-23", "AAA", 16.0),
        ("2026-12-23", "BBB", 16.0),
        ("2026-12-24", "AAA", 17.0),
    ]


@pytest.mark.parametrize(
    "last_date, next_trading_date",
    [("2026-12-18", "2026-12-21"), ("2026-12-31", "2027-01-04")],
    ids=["friday", "year_end"],
)
def test_no_date_is_added_after_the_last_day(last_date, next_trading_date):
    # A single date also works, although start and end were equal before
    result = add_vix(
        make_shares({"AAA": {last_date: 100.0}}),
        {last_date: 15.0, next_trading_date: 99.0},
    )

    assert result["date"].tolist() == [last_date]
    assert result["vix"].tolist() == [15.0]


@pytest.mark.parametrize(
    "vix_closes",
    [
        {"2026-12-22": 15.0, "2026-12-23": 16.0},
        {"2026-12-22": 15.0, "2026-12-23": 16.0, "2026-12-24": float("nan")},
    ],
    ids=["no_row", "empty_close"],
)
def test_missing_vix_close_is_not_invented(vix_closes):
    shares = make_shares(
        {"AAA": {"2026-12-22": 100.0, "2026-12-23": 110.0, "2026-12-24": 99.0}}
    )
    result = add_vix(shares, vix_closes)

    assert result["date"].tolist() == ["2026-12-22", "2026-12-23"]
    assert result["vix"].tolist() == [15.0, 16.0]


@pytest.mark.parametrize(
    "dates",
    [
        pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"]),
        [
            datetime.date(2026, 12, 22),
            datetime.date(2026, 12, 23),
            datetime.date(2026, 12, 24),
        ],
    ],
    ids=["datetime64", "python_date"],
)
def test_add_vix_merges_datetime_and_date_columns(dates):
    shares = pd.DataFrame(
        {
            "date": dates,
            "tic": ["AAA", "AAA", "AAA"],
            "close": [100.0, 110.0, 99.0],
        }
    )
    original = shares.copy()

    result = add_vix(
        shares, {"2026-12-22": 15.0, "2026-12-23": 16.0, "2026-12-24": 17.0}
    )

    pd.testing.assert_frame_equal(shares, original)
    assert result.columns.tolist() == ["date", "tic", "close", "vix"]
    assert result["date"].tolist() == list(dates)
    assert result["vix"].tolist() == [15.0, 16.0, 17.0]


def test_add_vix_aligns_intraday_timestamps_by_calendar_date():
    times = pd.to_datetime(
        [
            "2026-12-22 09:30",
            "2026-12-22 09:31",
            "2026-12-23 09:30",
            "2026-12-24 15:59",
        ]
    ).tz_localize("America/New_York")
    shares = pd.DataFrame(
        {
            "date": times,
            "tic": ["AAA"] * 4,
            "close": [100.0, 101.0, 110.0, 99.0],
        }
    )
    captured = {}

    def download(ticker, start, end, **kwargs):
        captured["start"] = start
        captured["end"] = end
        vix_closes = {"2026-12-22": 15.0, "2026-12-23": 16.0, "2026-12-24": 17.0}
        index = pd.to_datetime(list(vix_closes)).rename("Date")
        closes = list(vix_closes.values())
        columns = ["Open", "High", "Low", "Close", "Adj Close"]
        frame = pd.DataFrame({column: closes for column in columns}, index=index)
        frame["Volume"] = 0
        return frame[(index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))]

    with patch(
        "finrl.meta.preprocessor.yahoodownloader.yf.download", side_effect=download
    ):
        result = FeatureEngineer().add_vix(shares)

    assert captured == {"start": "2026-12-22", "end": "2026-12-25"}
    assert result["date"].tolist() == list(times)
    assert result["vix"].tolist() == [15.0, 15.0, 16.0, 17.0]
