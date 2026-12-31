from __future__ import annotations

import runpy
from unittest.mock import patch

import pandas as pd
import pytest

from finrl.meta.preprocessor import preprocessors


class _CapturedSplit(Exception):
    def __init__(self, df: pd.DataFrame):
        self.df = df


def _build_stub_fundamentals() -> pd.DataFrame:
    q_dates = [20180331, 20180630, 20180930, 20181231]
    specs = {
        "AAPL": {
            "oiadpq": [10.0, 10.0, 10.0, 50.0],
            "revtq": [100.0, 100.0, 100.0, 100.0],
            "niq": [10.0, 10.0, 10.0, 50.0],
            "atq": [500.0, 500.0, 500.0, 500.0],
            "teqq": [250.0, 250.0, 250.0, 250.0],
            "cogsq": [50.0, 50.0, 50.0, 70.0],
            "invtq": [20.0, 20.0, 20.0, 20.0],
            "rectq": [40.0, 40.0, 40.0, 40.0],
            "apq": [25.0, 25.0, 25.0, 25.0],
        },
        "MSFT": {
            "oiadpq": [20.0, 20.0, 20.0, 60.0],
            "revtq": [200.0, 200.0, 200.0, 200.0],
            "niq": [20.0, 20.0, 20.0, 60.0],
            "atq": [1000.0, 1000.0, 1000.0, 1000.0],
            "teqq": [400.0, 400.0, 400.0, 400.0],
            "cogsq": [100.0, 100.0, 100.0, 140.0],
            "invtq": [40.0, 40.0, 40.0, 40.0],
            "rectq": [80.0, 80.0, 80.0, 80.0],
            "apq": [50.0, 50.0, 50.0, 50.0],
        },
    }
    rows = []
    for tic, vals in specs.items():
        for idx, qdate in enumerate(q_dates):
            rows.append(
                {
                    "datadate": qdate,
                    "tic": tic,
                    "oiadpq": vals["oiadpq"][idx],
                    "revtq": vals["revtq"][idx],
                    "niq": vals["niq"][idx],
                    "atq": vals["atq"][idx],
                    "teqq": vals["teqq"][idx],
                    "epspiy": 2.0,
                    "ceqq": vals["teqq"][idx],
                    "cshoq": 50.0,
                    "dvpspq": 1.0,
                    "actq": 100.0,
                    "lctq": 50.0,
                    "cheq": 40.0,
                    "rectq": vals["rectq"][idx],
                    "cogsq": vals["cogsq"][idx],
                    "invtq": vals["invtq"][idx],
                    "apq": vals["apq"][idx],
                    "dlttq": 100.0,
                    "dlcq": 20.0,
                    "ltq": 300.0,
                }
            )
    return pd.DataFrame(rows)


def _build_stub_prices() -> pd.DataFrame:
    dates = sorted(
        set(
            pd.bdate_range("2018-03-29", periods=4).strftime("%Y-%m-%d").tolist()
            + pd.bdate_range("2018-09-27", periods=4).strftime("%Y-%m-%d").tolist()
            + pd.bdate_range("2018-12-20", periods=5).strftime("%Y-%m-%d").tolist()
            + pd.bdate_range("2019-01-02", periods=4).strftime("%Y-%m-%d").tolist()
            + ["2019-03-29"]
        )
    )
    rows = []
    for ti, tic in enumerate(["AAPL", "MSFT"]):
        for di, d in enumerate(dates):
            p = 100.0 + di + ti * 10
            rows.append(
                {
                    "date": d,
                    "open": p,
                    "high": p + 1.0,
                    "low": p - 1.0,
                    "close": p,
                    "volume": 1000,
                    "tic": tic,
                    "day": pd.Timestamp(d).day_of_week,
                }
            )
    return pd.DataFrame(rows)


class _StubDownloader:
    def __init__(self, start_date, end_date, ticker_list):
        self.start_date = start_date
        self.end_date = end_date
        self.ticker_list = ticker_list

    def fetch_data(self):
        return _build_stub_prices()


def _capture_split(df, start, end, target_date_col="date"):
    raise _CapturedSplit(df)


def _run_ratio_pipeline(fund_df: pd.DataFrame) -> pd.DataFrame:
    orig_read_csv = pd.read_csv

    def stub_read_csv(path, *args, **kwargs):
        if isinstance(path, str) and path.startswith("http"):
            return fund_df.copy()
        return orig_read_csv(path, *args, **kwargs)

    with patch(
        "finrl.meta.preprocessor.yahoodownloader.YahooDownloader",
        _StubDownloader,
    ):
        with patch.object(preprocessors, "data_split", _capture_split):
            with patch.object(pd, "read_csv", stub_read_csv):
                with pytest.raises(_CapturedSplit) as exc_info:
                    runpy.run_module(
                        "finrl.applications.stock_trading.fundamental_stock_trading",
                        run_name="__main__",
                    )
                return exc_info.value.df


def test_ttm_fundamental_ratios_include_current_quarter():
    df = _run_ratio_pipeline(_build_stub_fundamentals())
    q4 = pd.Timestamp("2018-12-31")

    aapl = df[(df["tic"] == "AAPL") & (df["date"] == q4)].iloc[0]
    assert aapl["OPM"] == pytest.approx(0.20)
    assert aapl["NPM"] == pytest.approx(0.20)
    assert aapl["ROA"] == pytest.approx(0.16)
    assert aapl["ROE"] == pytest.approx(0.32)
    assert aapl["inv_turnover"] == pytest.approx(11.0)
    assert aapl["acc_rec_turnover"] == pytest.approx(10.0)
    assert aapl["acc_pay_turnover"] == pytest.approx(8.8)

    msft = df[(df["tic"] == "MSFT") & (df["date"] == q4)].iloc[0]
    assert msft["OPM"] == pytest.approx(0.15)
    assert msft["NPM"] == pytest.approx(0.15)
    assert msft["ROA"] == pytest.approx(0.12)
    assert msft["ROE"] == pytest.approx(0.30)
    assert msft["inv_turnover"] == pytest.approx(11.0)
    assert msft["acc_rec_turnover"] == pytest.approx(10.0)
    assert msft["acc_pay_turnover"] == pytest.approx(8.8)


def test_ttm_ratios_warmup_and_multi_quarter_accumulation():
    df = _run_ratio_pipeline(_build_stub_fundamentals())
    cols = [
        "OPM",
        "NPM",
        "ROA",
        "ROE",
        "inv_turnover",
        "acc_rec_turnover",
        "acc_pay_turnover",
    ]
    q3 = pd.Timestamp("2018-09-28")
    aapl_q3 = df[(df["tic"] == "AAPL") & (df["date"] == q3)].iloc[0]
    for col in cols:
        assert aapl_q3[col] == 0.0

    q_dates = [20180329, 20180629, 20180928, 20181231, 20190329]
    rows = []
    for qdate, op, rev in zip(q_dates, [10.0, 20.0, 30.0, 40.0, 50.0], [100.0] * 5):
        rows.append(
            {
                "datadate": qdate,
                "tic": "AAPL",
                "oiadpq": op,
                "revtq": rev,
                "niq": op,
                "atq": 500.0,
                "teqq": 250.0,
                "epspiy": 2.0,
                "ceqq": 250.0,
                "cshoq": 50.0,
                "dvpspq": 1.0,
                "actq": 100.0,
                "lctq": 50.0,
                "cheq": 40.0,
                "rectq": 40.0,
                "cogsq": rev - op,
                "invtq": 20.0,
                "apq": 25.0,
                "dlttq": 100.0,
                "dlcq": 20.0,
                "ltq": 300.0,
            }
        )
    df5 = _run_ratio_pipeline(pd.DataFrame(rows))

    q4_2018 = df5[
        (df5["tic"] == "AAPL") & (df5["date"] == pd.Timestamp("2018-12-31"))
    ].iloc[0]
    q1_2019 = df5[
        (df5["tic"] == "AAPL") & (df5["date"] == pd.Timestamp("2019-03-29"))
    ].iloc[0]
    assert q4_2018["OPM"] == pytest.approx(0.25)
    assert q1_2019["OPM"] == pytest.approx(0.35)
