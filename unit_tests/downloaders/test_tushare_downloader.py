from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

pytest.importorskip("tushare")

from finrl.meta.preprocessor.tusharedownloader import TushareDownloader  # noqa: E402


def _make_hist_frame(dates: list[str], base: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [base + i for i in range(len(dates))],
            "high": [base + i + 1.0 for i in range(len(dates))],
            "close": [base + i + 0.5 for i in range(len(dates))],
            "low": [base + i - 1.0 for i in range(len(dates))],
            "volume": [1000.0 * (i + 1) for i in range(len(dates))],
            "price_change": [0.5] * len(dates),
            "p_change": [0.5] * len(dates),
            "ma5": [base] * len(dates),
            "ma10": [base] * len(dates),
            "ma20": [base] * len(dates),
            "v_ma5": [1000.0] * len(dates),
            "v_ma10": [1000.0] * len(dates),
            "v_ma20": [1000.0] * len(dates),
            "turnover": [1.0] * len(dates),
        },
        index=pd.Index(dates, name="date"),
    )


def test_fetch_data_preserves_dates_and_drops_ma_columns():
    first = _make_hist_frame(["2024-01-02", "2024-01-03"], 100.0).iloc[::-1]
    second = _make_hist_frame(["2024-01-02", "2024-01-03"], 200.0).iloc[::-1]

    with patch(
        "finrl.meta.preprocessor.tusharedownloader.ts.get_hist_data",
        side_effect=[first, second],
    ) as mock_get_hist:
        result = TushareDownloader(
            start_date="2024-01-02",
            end_date="2024-01-03",
            ticker_list=["600000.SH", "000001.SZ"],
        ).fetch_data()

    assert [call.args for call in mock_get_hist.call_args_list] == [
        ("600000",),
        ("000001",),
    ]
    assert result["date"].tolist() == [
        "2024-01-02",
        "2024-01-02",
        "2024-01-03",
        "2024-01-03",
    ]
    assert result["tic"].tolist() == ["000001", "600000", "000001", "600000"]
    assert result["open"].tolist() == [200.0, 100.0, 201.0, 101.0]
    assert result["high"].tolist() == [201.0, 101.0, 202.0, 102.0]
    assert result["low"].tolist() == [199.0, 99.0, 200.0, 100.0]
    assert result["close"].tolist() == [200.5, 100.5, 201.5, 101.5]
    assert result["volume"].tolist() == [1000.0, 1000.0, 2000.0, 2000.0]
    assert result["day"].tolist() == [1, 1, 2, 2]
    for dropped in [
        "price_change",
        "p_change",
        "ma5",
        "ma10",
        "ma20",
        "v_ma5",
        "v_ma10",
        "v_ma20",
    ]:
        assert dropped not in result.columns


def test_fetch_data_skips_empty_or_none_tickers_and_raises_when_all_empty():
    valid = _make_hist_frame(["2024-01-02"], 50.0)
    empty = _make_hist_frame([], 10.0)

    with patch(
        "finrl.meta.preprocessor.tusharedownloader.ts.get_hist_data",
        side_effect=[None, empty, valid],
    ):
        result = TushareDownloader(
            start_date="2024-01-02",
            end_date="2024-01-03",
            ticker_list=["999999.SH", "888888.SH", "600000.SH"],
        ).fetch_data()

    assert result["date"].tolist() == ["2024-01-02"]
    assert result["tic"].tolist() == ["600000"]
    assert result["close"].tolist() == [50.5]

    with patch(
        "finrl.meta.preprocessor.tusharedownloader.ts.get_hist_data",
        side_effect=[None, empty],
    ):
        with pytest.raises(ValueError, match="no data is fetched"):
            TushareDownloader(
                start_date="2024-01-02",
                end_date="2024-01-03",
                ticker_list=["999999.SH", "888888.SH"],
            ).fetch_data()
