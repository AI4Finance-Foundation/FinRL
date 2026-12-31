from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.data_processors.processor_wrds import WrdsProcessor


class _FakeWrdsDB:
    def __init__(self, rows_by_date: dict[str, pd.DataFrame]):
        self.rows_by_date = rows_by_date
        self.queries: list[tuple[str, dict | None]] = []

    def raw_sql(self, sql: str, params=None) -> pd.DataFrame:
        self.queries.append((sql, params))
        for date_key, frame in self.rows_by_date.items():
            if f"ctm_{date_key}" in sql:
                return frame.copy()
        return pd.DataFrame(columns=["date", "time_m", "sym_root", "size", "price"])


def _make_ticks(date_str: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [date_str] * 4,
            "time_m": ["09:30:00", "09:30:30", "09:31:00", "16:00:00"],
            "sym_root": ["AAPL"] * 4,
            "size": [100, 200, 150, 50],
            "price": [130.0, 131.0, 132.0, 133.0],
        }
    )


def test_wrds_download_data_fetches_and_concatenates_trading_days():
    proc = WrdsProcessor(if_offline=True)
    db = _FakeWrdsDB(
        {
            "20210104": _make_ticks("2021-01-04"),
            "20210105": _make_ticks("2021-01-05"),
        }
    )
    proc.db = db

    df = proc.download_data(
        start_date="2021-01-04",
        end_date="2021-01-05",
        ticker_list=["AAPL"],
        time_interval="60",
    )

    assert len(db.queries) == 2
    assert list(df.columns) == ["time", "open", "high", "low", "close", "volume", "tic"]
    assert len(df) == 782
    assert df["tic"].unique().tolist() == ["AAPL"]
    first_bar = df.iloc[0]
    assert first_bar["time"] == pd.Timestamp("2021-01-04 09:30:00")
    assert first_bar["open"] == pytest.approx(130.0)
    assert first_bar["high"] == pytest.approx(131.0)
    assert first_bar["low"] == pytest.approx(130.0)
    assert first_bar["close"] == pytest.approx(131.0)
    assert first_bar["volume"] == 300
    assert df.iloc[-1]["time"] == pd.Timestamp("2021-01-05 16:00:00")


def test_wrds_download_data_skips_empty_trading_day_results():
    proc = WrdsProcessor(if_offline=True)
    proc.db = _FakeWrdsDB(
        {
            "20210104": pd.DataFrame(
                columns=["date", "time_m", "sym_root", "size", "price"]
            ),
            "20210105": _make_ticks("2021-01-05"),
        }
    )

    df = proc.download_data(
        start_date="2021-01-04",
        end_date="2021-01-05",
        ticker_list=["AAPL"],
        time_interval="60",
    )

    assert len(df) == 391
    assert df["time"].dt.strftime("%Y-%m-%d").unique().tolist() == ["2021-01-05"]
    assert df.iloc[0]["close"] == pytest.approx(131.0)


def test_wrds_download_data_raises_value_error_when_all_days_empty():
    proc = WrdsProcessor(if_offline=True)
    proc.db = _FakeWrdsDB(
        {
            "20210104": pd.DataFrame(
                columns=["date", "time_m", "sym_root", "size", "price"]
            ),
        }
    )

    with pytest.raises(ValueError, match="Empty Data under input parameters!"):
        proc.download_data(
            start_date="2021-01-04",
            end_date="2021-01-04",
            ticker_list=["AAPL"],
            time_interval="60",
        )
