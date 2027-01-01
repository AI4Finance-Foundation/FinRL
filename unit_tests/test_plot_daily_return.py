from __future__ import annotations

import pandas as pd
import pytest

from finrl.plot import backtest_plot
from finrl.plot import backtest_stats
from finrl.plot import convert_daily_return_to_pyfolio_ts
from finrl.plot import get_daily_return


@pytest.mark.parametrize(
    "dates",
    [
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        pd.date_range("2024-01-02", periods=4, freq="D", tz="UTC"),
        [
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
            "2024-01-04T00:00:00Z",
            "2024-01-05T00:00:00Z",
        ],
    ],
)
def test_get_daily_return_utc_and_naive_dates(dates):
    df = pd.DataFrame({"date": dates, "account_value": [100.0, 102.0, 101.0, 105.0]})
    original = df.copy()

    returns = get_daily_return(df)

    assert str(returns.index.tz) == "UTC"
    assert returns.index.strftime("%Y-%m-%d").tolist() == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05",
    ]
    assert pd.isna(returns.iloc[0])
    assert returns.iloc[1:].tolist() == pytest.approx([0.02, -1.0 / 102.0, 4.0 / 101.0])
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("tz", ["Asia/Shanghai", "US/Eastern"])
@pytest.mark.parametrize("hour", [0, 20])
def test_get_daily_return_keeps_the_calendar_date(tz, hour):
    dates = pd.date_range(f"2024-03-08 {hour:02d}:00", periods=4, freq="D", tz=tz)
    df = pd.DataFrame({"date": dates, "account_value": [100.0, 102.0, 101.0, 105.0]})

    returns = get_daily_return(df)

    assert str(returns.index.tz) == "UTC"
    assert returns.index.strftime("%Y-%m-%d").tolist() == [
        "2024-03-08",
        "2024-03-09",
        "2024-03-10",
        "2024-03-11",
    ]
    assert returns.iloc[1:].tolist() == pytest.approx([0.02, -1.0 / 102.0, 4.0 / 101.0])


def test_convert_daily_return_to_pyfolio_ts_accepts_tz_aware_dates():
    df = pd.DataFrame(
        {
            "date": pd.date_range(
                "2024-01-02 16:00:00", periods=3, freq="D", tz="US/Eastern"
            ),
            "daily_return": [0.0, 0.05, -0.02],
        }
    )
    original = df.copy()

    ts = convert_daily_return_to_pyfolio_ts(df)

    assert str(ts.index.tz) == "UTC"
    assert [t.isoformat() for t in ts.index] == [
        "2024-01-02T16:00:00+00:00",
        "2024-01-03T16:00:00+00:00",
        "2024-01-04T16:00:00+00:00",
    ]
    assert ts.tolist() == pytest.approx([0.0, 0.05, -0.02])
    pd.testing.assert_frame_equal(df, original)


def test_backtest_stats_accepts_tz_aware_dates():
    naive_df = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "account_value": [100.0, 102.0, 101.0, 105.0],
        }
    )
    utc_df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=4, freq="D", tz="UTC"),
            "account_value": [100.0, 102.0, 101.0, 105.0],
        }
    )

    naive_stats = backtest_stats(naive_df)
    utc_stats = backtest_stats(utc_df)

    assert utc_stats["Cumulative returns"] == pytest.approx(
        naive_stats["Cumulative returns"]
    )
    assert utc_stats["Annual return"] == pytest.approx(naive_stats["Annual return"])


@pytest.mark.parametrize("hour", [0, 16])
def test_backtest_plot_joins_aware_dates_to_naive_baseline(monkeypatch, hour):
    dates = pd.date_range(f"2024-01-02 {hour:02d}:00", periods=3, tz="Asia/Shanghai")
    df = pd.DataFrame({"date": dates, "account_value": [100.0, 102.0, 105.0]})
    baseline = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "close": [10.0, 11.0, 13.2]}
    )
    captured = {}
    monkeypatch.setattr("finrl.plot.get_baseline", lambda **kwargs: baseline.copy())
    monkeypatch.setattr("finrl.plot.pyfolio.create_full_tear_sheet", captured.update)

    backtest_plot(df)

    benchmark = captured["benchmark_rets"]
    assert benchmark.index.equals(captured["returns"].index)
    assert benchmark.iloc[1:].tolist() == pytest.approx([0.1, 0.2])
