from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from finrl.meta.data_processors.processor_eodhd import EodhdProcessor
from finrl.meta.data_processors.processor_wrds import WrdsProcessor


def _load_sinopac_processor(monkeypatch):
    if "shioaji" not in sys.modules:
        sj = types.ModuleType("shioaji")
        sj.Exchange = object
        sj.TickSTKv1 = object
        sj.Shioaji = object
        monkeypatch.setitem(sys.modules, "shioaji", sj)
    if "talib" not in sys.modules:
        talib = types.ModuleType("talib")
        talib.get_functions = lambda: []
        talib.abstract = types.SimpleNamespace()
        monkeypatch.setitem(sys.modules, "talib", talib)
    from finrl.meta.data_processors.processor_sinopac import SinopacProcessor

    return SinopacProcessor


def _make_frames(time_col: str, price_col: str):
    dates = pd.bdate_range("2020-01-01", periods=10)
    rows = [
        {time_col: dt, "tic": tic, price_col: float(val)}
        for dt, pair in zip(
            dates,
            [
                (98.0, 195.0),
                (102.0, 205.0),
                (99.0, 198.0),
                (104.0, 210.0),
                (101.0, 202.0),
                (97.0, 215.0),
                (106.0, 208.0),
                (103.0, 212.0),
                (107.0, 200.0),
                (105.0, 218.0),
            ],
        )
        for tic, val in zip(("A", "B"), pair)
    ]
    asc = pd.DataFrame(rows)
    desc = asc.sort_values(time_col, ascending=False).reset_index(drop=True)

    grouped_missing = asc[
        ~((asc["tic"] == "A") & (asc[time_col] == dates[1]))
    ].reset_index(drop=True)
    by_date = grouped_missing.sort_values([time_col, "tic"]).reset_index(drop=True)
    by_tic = grouped_missing.sort_values(["tic", time_col]).reset_index(drop=True)
    return asc, desc, by_date, by_tic


@pytest.mark.parametrize(
    "processor_factory,time_col,price_col",
    [
        (lambda: WrdsProcessor(if_offline=True), "date", "close"),
        (lambda: EodhdProcessor(), "date", "close"),
    ],
)
def test_calculate_turbulence_is_invariant_to_descending_input_order(
    processor_factory, time_col, price_col
):
    asc, desc, _, _ = _make_frames(time_col, price_col)
    proc = processor_factory()

    expected = proc.calculate_turbulence(asc, time_period=3)
    actual = proc.calculate_turbulence(desc, time_period=3)

    pd.testing.assert_series_equal(actual[time_col], expected[time_col])
    assert actual["turbulence"].tolist() == pytest.approx(
        expected["turbulence"].tolist()
    )
    assert actual["turbulence"].iloc[5] == pytest.approx(expected["turbulence"].iloc[5])
    assert actual["turbulence"].iloc[5] > 0


@pytest.mark.parametrize(
    "processor_factory,time_col,price_col",
    [
        (lambda: WrdsProcessor(if_offline=True), "date", "close"),
        (lambda: EodhdProcessor(), "date", "close"),
    ],
)
def test_calculate_turbulence_handles_ticker_grouped_missing_date(
    processor_factory, time_col, price_col
):
    _, _, by_date, by_tic = _make_frames(time_col, price_col)
    proc = processor_factory()

    expected = proc.calculate_turbulence(by_date, time_period=3)
    actual = proc.calculate_turbulence(by_tic, time_period=3)

    pd.testing.assert_series_equal(actual[time_col], expected[time_col])
    assert actual["turbulence"].iloc[3:].gt(0).any()
    assert actual["turbulence"].tolist() == pytest.approx(
        expected["turbulence"].tolist()
    )


def test_sinopac_calculate_turbulence_handles_unsorted_and_missing_dates(monkeypatch):
    SinopacProcessor = _load_sinopac_processor(monkeypatch)
    asc, desc, by_date, by_tic = _make_frames("timestamp", "Close")
    proc = SinopacProcessor(api=object())

    expected_asc = proc.calculate_turbulence(asc, time_period=3)
    actual_desc = proc.calculate_turbulence(desc, time_period=3)
    pd.testing.assert_series_equal(actual_desc["timestamp"], expected_asc["timestamp"])
    assert actual_desc["turbulence"].tolist() == pytest.approx(
        expected_asc["turbulence"].tolist()
    )

    expected_by_date = proc.calculate_turbulence(by_date, time_period=3)
    actual_by_tic = proc.calculate_turbulence(by_tic, time_period=3)
    pd.testing.assert_series_equal(
        actual_by_tic["timestamp"], expected_by_date["timestamp"]
    )
    assert actual_by_tic["turbulence"].iloc[3:].gt(0).any()
    assert actual_by_tic["turbulence"].tolist() == pytest.approx(
        expected_by_date["turbulence"].tolist()
    )
