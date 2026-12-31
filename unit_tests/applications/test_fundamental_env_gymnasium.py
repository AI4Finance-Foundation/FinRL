from __future__ import annotations

import runpy
from unittest.mock import Mock
from unittest.mock import patch

import pandas as pd

from finrl import plot as finrl_plot
from finrl.agents.stablebaselines3.models import DRLAgent


def _build_stub_prices() -> pd.DataFrame:
    dates = (
        pd.bdate_range("2018-12-20", periods=5).strftime("%Y-%m-%d").tolist()
        + pd.bdate_range("2019-01-02", periods=6).strftime("%Y-%m-%d").tolist()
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


def _build_stub_fundamentals() -> pd.DataFrame:
    rows = []
    for tic in ("AAPL", "MSFT"):
        for q, qdate in enumerate([20180331, 20180630, 20180930, 20181231]):
            rows.append(
                {
                    "datadate": qdate,
                    "tic": tic,
                    "oiadpq": 10.0 + q,
                    "revtq": 100.0,
                    "niq": 8.0 + q,
                    "atq": 500.0,
                    "teqq": 200.0,
                    "epspiy": 2.0,
                    "ceqq": 200.0,
                    "cshoq": 50.0,
                    "dvpspq": 1.0,
                    "actq": 100.0,
                    "lctq": 50.0,
                    "cheq": 40.0,
                    "rectq": 20.0,
                    "cogsq": 60.0,
                    "invtq": 15.0,
                    "apq": 10.0,
                    "dlttq": 100.0,
                    "dlcq": 20.0,
                    "ltq": 300.0,
                }
            )
    return pd.DataFrame(rows)


class _StubDownloader:
    def __init__(self, start_date, end_date, ticker_list):
        self.start_date = start_date
        self.end_date = end_date
        self.ticker_list = ticker_list

    def fetch_data(self):
        if self.ticker_list == ["^DJI"]:
            dates = (
                pd.bdate_range("2018-12-20", periods=5).strftime("%Y-%m-%d").tolist()
                + pd.bdate_range("2019-01-02", periods=6).strftime("%Y-%m-%d").tolist()
            )
            return pd.DataFrame(
                [{"date": d, "close": 30000.0 + i * 100.0} for i, d in enumerate(dates)]
            )
        return _build_stub_prices()


def test_fundamental_stock_trading_runs_end_to_end_with_sb3_gymnasium(
    monkeypatch, tmp_path
):
    fund_df = _build_stub_fundamentals()
    orig_read_csv = pd.read_csv

    def stub_read_csv(path, *args, **kwargs):
        if isinstance(path, str) and path.startswith("http"):
            return fund_df.copy()
        return orig_read_csv(path, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    with patch(
        "finrl.meta.preprocessor.yahoodownloader.YahooDownloader",
        _StubDownloader,
    ):
        with patch(
            "finrl.plot.get_baseline",
            lambda ticker, start, end: _StubDownloader(
                start, end, [ticker]
            ).fetch_data(),
        ):
            with patch.object(
                DRLAgent,
                "train_model",
                staticmethod(lambda model, **kw: model),
            ):
                with patch.object(finrl_plot, "backtest_plot", Mock()):
                    with patch.object(pd, "read_csv", stub_read_csv):
                        runpy.run_module(
                            "finrl.applications.stock_trading.fundamental_stock_trading",
                            run_name="__main__",
                        )

    csvs = sorted((tmp_path / "results").glob("perf_stats_all_sac_*.csv"))
    assert len(csvs) == 1
    stats = pd.read_csv(csvs[0], index_col=0)
    assert list(stats.columns) == ["0"]
    assert "Annual return" in stats.index
    assert "Sharpe ratio" in stats.index
