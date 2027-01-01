from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.data_processors.processor_wrds import WrdsProcessor


class _FakeWrdsDB:
    def raw_sql(self, sql: str, params=None) -> pd.DataFrame:
        syms = tuple((params or {}).get("syms", ()))
        if syms == ("VIXY",):
            return pd.DataFrame(
                {
                    "date": ["2021-01-04"] * 4,
                    "time_m": ["09:30:00", "09:31:00", "09:32:00", "16:00:00"],
                    "sym_root": ["VIXY"] * 4,
                    "size": [10, 0, 12, 5],
                    "price": [22.5, 0.0, 23.0, 24.0],
                }
            )
        rows = []
        for sym, base in (("AAPL", 130.0), ("MSFT", 210.0)):
            if sym in syms:
                for minute, offset in (
                    ("09:30:00", 0.0),
                    ("09:31:00", 1.0),
                    ("09:32:00", 2.0),
                    ("16:00:00", 3.0),
                ):
                    rows.append(
                        {
                            "date": "2021-01-04",
                            "time_m": minute,
                            "sym_root": sym,
                            "size": 100,
                            "price": base + offset,
                        }
                    )
        return pd.DataFrame(rows)


def _download_clean_wrds() -> tuple[WrdsProcessor, pd.DataFrame]:
    proc = WrdsProcessor(if_offline=True)
    proc.db = _FakeWrdsDB()
    raw = proc.download_data(
        start_date="2021-01-04",
        end_date="2021-01-04",
        ticker_list=["AAPL", "MSFT"],
        time_interval="60",
    )
    return proc, proc.clean_data(raw)


def test_wrds_add_vix_merges_vixy_on_date_after_indicators():
    proc, cleaned = _download_clean_wrds()
    featured = proc.add_technical_indicator(cleaned, tech_indicator_list=["macd"])

    result = proc.add_vix(featured)

    prices, _, volatility = proc.df_to_array(result, ["macd"], if_vix=True)
    assert prices[0].tolist() == pytest.approx([130.0, 210.0])
    assert volatility[:3].tolist() == pytest.approx([22.5, 22.5, 23.0])

    assert "close" in result.columns
    assert "close_x" not in result.columns
    assert "close_y" not in result.columns
    assert "VIXY" in result.columns
    assert "date" in result.columns
    assert len(result) == 780

    aapl = result[result["tic"] == "AAPL"].reset_index(drop=True)
    assert len(aapl) == 390
    assert aapl.iloc[:3]["close"].tolist() == pytest.approx([130.0, 131.0, 132.0])
    assert aapl.iloc[:3]["VIXY"].tolist() == pytest.approx([22.5, 22.5, 23.0])
    assert aapl.iloc[-1]["date"] == pd.Timestamp("2021-01-04 15:59:00")
    assert aapl.iloc[-1]["VIXY"] == pytest.approx(23.0)

    msft = result[result["tic"] == "MSFT"].reset_index(drop=True)
    assert len(msft) == 390
    assert msft.iloc[:3]["close"].tolist() == pytest.approx([210.0, 211.0, 212.0])
    assert msft.iloc[:3]["VIXY"].tolist() == pytest.approx([22.5, 22.5, 23.0])


def test_wrds_add_vix_merges_vixy_on_time_before_indicators():
    proc, cleaned = _download_clean_wrds()

    result = proc.add_vix(cleaned)

    assert "time" in result.columns
    assert "date" not in result.columns
    assert "close" in result.columns
    assert "VIXY" in result.columns
    assert len(result) == 780
    aapl = result[result["tic"] == "AAPL"].reset_index(drop=True)
    assert aapl.iloc[:3]["close"].tolist() == pytest.approx([130.0, 131.0, 132.0])
    assert aapl.iloc[:3]["VIXY"].tolist() == pytest.approx([22.5, 22.5, 23.0])
    assert aapl.iloc[-1]["time"] == pd.Timestamp("2021-01-04 15:59:00")


def test_wrds_add_vix_checks_for_missing_bars(monkeypatch):
    proc, cleaned = _download_clean_wrds()
    incomplete = cleaned[cleaned["tic"] == "AAPL"].iloc[1:]
    monkeypatch.setattr(proc, "download_data", lambda **kwargs: incomplete)
    monkeypatch.setattr(proc, "clean_data", lambda frame: frame)

    with pytest.raises(ValueError, match="missing"):
        proc.add_vix(cleaned)
