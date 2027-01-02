from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.meta.data_processors.processor_eodhd import EodhdProcessor


def _write_ticker_csv(path, datetimes, volumes, ticker, close=100.5):
    pd.DataFrame(
        {
            "datetime": datetimes,
            "open": [close] * len(datetimes),
            "high": [close + 1.0] * len(datetimes),
            "low": [close - 1.0] * len(datetimes),
            "close": [close] * len(datetimes),
            "volume": volumes,
            "ticker": [ticker] * len(datetimes),
        }
    ).to_csv(path, index=False)


def test_process_after_dl_casts_all_non_vix_volumes_to_int(tmp_path):
    dates = ["2016-01-04 09:30:00", "2016-01-04 09:31:00"]
    _write_ticker_csv(tmp_path / "a_AAPL.csv", dates, [100.0, 200.0], "AAPL", 130.0)
    _write_ticker_csv(tmp_path / "b_MSFT.csv", dates, [500.0, 600.0], "MSFT", 210.0)

    result = EodhdProcessor(csv_folder=str(tmp_path)).process_after_dl()

    assert np.issubdtype(result["volume"].dtype, np.integer)
    assert sorted(result["volume"].tolist()) == [100, 200, 500, 600]


def test_process_after_dl_ignores_excluded_ticker_with_nan_volume_last(
    tmp_path, monkeypatch
):
    dates = [
        "2016-01-04 09:30:00",
        "2016-01-04 09:31:00",
        "2016-01-05 09:30:00",
        "2016-01-05 09:31:00",
    ]
    _write_ticker_csv(
        tmp_path / "a_AAPL.csv",
        dates,
        [100.0, 200.0, 300.0, 400.0],
        "AAPL",
        130.0,
    )
    _write_ticker_csv(
        tmp_path / "b_MSFT.csv",
        dates,
        [500.0, 600.0, 700.0, 800.0],
        "MSFT",
        210.0,
    )
    _write_ticker_csv(
        tmp_path / "z_SPARSE.csv",
        [dates[0]],
        [np.nan],
        "SPARSE",
        5.0,
    )
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_eodhd.os.listdir",
        lambda _path: ["a_AAPL.csv", "b_MSFT.csv", "z_SPARSE.csv"],
    )

    result = EodhdProcessor(csv_folder=str(tmp_path)).process_after_dl()

    assert set(result["ticker"].unique()) == {"AAPL", "MSFT"}
    assert np.issubdtype(result["volume"].dtype, np.integer)
    assert sorted(result["volume"].tolist()) == [100, 200, 300, 400, 500, 600, 700, 800]
    assert sorted(result["Day"].unique().tolist()) == [0, 1]


def test_process_after_dl_preserves_vix_nan_volume(tmp_path, monkeypatch):
    dates = ["2016-01-04 09:30:00", "2016-01-04 09:31:00"]
    _write_ticker_csv(tmp_path / "a_AAPL.csv", dates, [100.0, 200.0], "AAPL", 130.0)
    _write_ticker_csv(tmp_path / "z_VIX.csv", dates, [np.nan, np.nan], "VIX", 20.0)
    monkeypatch.setattr(
        "finrl.meta.data_processors.processor_eodhd.os.listdir",
        lambda _path: ["a_AAPL.csv", "z_VIX.csv"],
    )

    result = EodhdProcessor(csv_folder=str(tmp_path)).process_after_dl()

    assert set(result["ticker"].unique()) == {"AAPL", "VIX"}
    assert result[result["ticker"] == "AAPL"]["volume"].tolist() == [100.0, 200.0]
    assert result[result["ticker"] == "VIX"]["volume"].isna().all()
