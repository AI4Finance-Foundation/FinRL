from __future__ import annotations

from datetime import date
from datetime import datetime
from datetime import timezone
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

pytest.importorskip("ib_insync")

from ib_insync.objects import BarData  # noqa: E402

from finrl.meta.preprocessor.ibkrdownloader import ibkrdownloader  # noqa: E402


class _FakeIB:
    def __init__(self, bars_by_tic: dict[str, list] | None = None, fail: bool = False):
        self.bars_by_tic = bars_by_tic or {}
        self.fail = fail
        self.disconnected = False
        self.calls: list[tuple[str, str, str]] = []

    def qualifyContracts(self, contract) -> None:
        return None

    def reqHistoricalData(self, contract, **kwargs) -> list:
        self.calls.append(
            (contract.symbol, kwargs["durationStr"], kwargs["barSizeSetting"])
        )
        if self.fail:
            raise RuntimeError("historical data request failed")
        return self.bars_by_tic.get(contract.symbol, [])

    def disconnect(self) -> None:
        self.disconnected = True


def _make_downloader(
    ticker_list: list[str],
    interval: str,
    bars_by_tic: dict[str, list] | None = None,
    fail: bool = False,
) -> tuple[ibkrdownloader, _FakeIB]:
    dl = ibkrdownloader(
        start_date="2024-01-01",
        end_date="2024-01-03",
        ticker_list=ticker_list,
        interval=interval,
    )
    fake_ib = _FakeIB(bars_by_tic=bars_by_tic, fail=fail)
    dl.connect2ibkr = lambda: setattr(dl, "ib", fake_ib)
    return dl, fake_ib


def test_fetch_data_handles_intraday_tz_aware_and_string_dates():
    bars = {
        "AAPL": [
            BarData(
                date=datetime(2023, 12, 29, 14, 30, tzinfo=timezone.utc),
                open=99.0,
                high=100.0,
                low=98.0,
                close=99.5,
                volume=900,
            ),
            BarData(
                date=datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1000,
            ),
            BarData(
                date=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
                open=100.5,
                high=102.0,
                low=100.0,
                close=101.5,
                volume=1200,
            ),
        ],
        "MSFT": [
            BarData(
                date=datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc),
                open=200.0,
                high=201.0,
                low=199.0,
                close=200.5,
                volume=800,
            ),
        ],
    }
    dl, fake_ib = _make_downloader(["AAPL", "MSFT"], "1 hour", bars)

    df = dl.fetch_data()

    assert fake_ib.disconnected is True
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert df["tic"].tolist() == ["AAPL", "MSFT", "AAPL"]
    assert df["close"].tolist() == pytest.approx([100.5, 200.5, 101.5])
    assert df.index.tolist() == [0, 0, 1]

    ny_bars = {
        "AAPL": [
            BarData(
                date=datetime(2023, 12, 29, 9, 30, tzinfo=ZoneInfo("America/New_York")),
                open=99.0,
                high=100.0,
                low=98.0,
                close=99.5,
                volume=900,
            ),
            BarData(
                date=datetime(2024, 1, 2, 9, 30, tzinfo=ZoneInfo("America/New_York")),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1000,
            ),
        ]
    }
    dl_ny, ib_ny = _make_downloader(["AAPL"], "1 hour", ny_bars)
    df_ny = dl_ny.fetch_data()
    assert ib_ny.disconnected is True
    assert len(df_ny) == 1
    assert df_ny["close"].tolist() == pytest.approx([100.5])

    str_bars = {
        "AAPL": [
            BarData(
                date="20231229  14:30:00",
                open=99.0,
                high=100.0,
                low=98.0,
                close=99.5,
                volume=900,
            ),
            BarData(
                date="20240102  14:30:00",
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1000,
            ),
        ]
    }
    dl_str, ib_str = _make_downloader(["AAPL"], "1 hour", str_bars)
    df_str = dl_str.fetch_data()

    assert ib_str.disconnected is True
    assert df_str["date"].tolist() == ["20240102  14:30:00"]
    assert df_str["close"].tolist() == pytest.approx([100.5])


def test_fetch_data_skips_empty_tickers_and_returns_empty_frame_when_none():
    partial_bars = {
        "AAPL": [
            BarData(
                date=date(2024, 1, 1),
                open=99.0,
                high=100.0,
                low=98.0,
                close=99.5,
                volume=900,
            ),
            BarData(
                date=date(2024, 1, 2),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1000,
            ),
        ],
        "MSFT": [],
    }
    dl_part, ib_part = _make_downloader(["AAPL", "MSFT"], "1 day", partial_bars)
    df_part = dl_part.fetch_data()

    assert ib_part.disconnected is True
    assert df_part["tic"].tolist() == ["AAPL"]
    assert df_part["date"].tolist() == [date(2024, 1, 2)]
    assert df_part["close"].tolist() == pytest.approx([100.5])

    dl_empty, ib_empty = _make_downloader(["AAPL"], "1 day", {"AAPL": []})
    df_empty = dl_empty.fetch_data()

    assert ib_empty.disconnected is True
    assert df_empty.empty
    assert list(df_empty.columns) == [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tic",
    ]


def test_fetch_data_always_disconnects_on_request_error():
    dl, fake_ib = _make_downloader(["AAPL"], "1 day", fail=True)

    with pytest.raises(RuntimeError, match="historical data request failed"):
        dl.fetch_data()

    assert fake_ib.disconnected is True
