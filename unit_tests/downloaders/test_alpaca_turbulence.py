from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from finrl.meta.data_processors.processor_alpaca import AlpacaProcessor


def _make_frame(prices_a, prices_b):
    dates = pd.date_range(
        "2024-07-01 09:30", periods=len(prices_a), freq="min", tz="UTC"
    )
    return pd.DataFrame(
        [
            {"timestamp": dt, "tic": tic, "close": float(val)}
            for dt, pa, pb in zip(dates, prices_a, prices_b)
            for tic, val in (("AAA", pa), ("BBB", pb))
        ]
    )


def test_calculate_turbulence_normal_unchanged():
    proc = AlpacaProcessor(client=object())
    df = _make_frame(
        [98, 102, 99, 104, 101, 97, 106, 103, 107, 105],
        [195, 205, 198, 210, 202, 215, 208, 212, 200, 218],
    )
    res = proc.calculate_turbulence(df, time_period=3)

    assert len(res) == 10
    assert np.all(np.isfinite(res["turbulence"].to_numpy()))
    assert res["turbulence"].iloc[5] > 0


def test_calculate_turbulence_and_add_turbulence_handle_mid_zero_price():
    proc = AlpacaProcessor(client=object())
    base_b = [20.0, 21.0, 19.5, 20.5, 20.2, 19.8, 20.1, 20.8, 20.4, 20.9]
    df = _make_frame(
        [10.0, 11.0, 10.5, 11.2, 10.8, 0.0, 10.4, 10.9, 11.1, 10.7], base_b
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        turb = proc.calculate_turbulence(df, time_period=3)
        merged = proc.add_turbulence(df, time_period=3)

    assert not caught
    assert len(turb) == 10
    assert np.all(np.isfinite(turb["turbulence"].to_numpy()))
    assert (turb["turbulence"] >= 0).all()
    assert turb["turbulence"].iloc[5:].gt(0).any()
    assert "turbulence" in merged.columns
    assert np.all(np.isfinite(merged["turbulence"].to_numpy()))


def test_calculate_turbulence_handles_late_zero_price_without_losing_valid_ticker():
    proc = AlpacaProcessor(client=object())
    base_b = [20.0, 21.0, 19.5, 20.5, 20.2, 19.8, 20.1, 20.8, 20.4, 20.9]
    df = _make_frame(
        [10.0, 11.0, 10.5, 11.2, 10.8, 10.4, 10.9, 11.1, 0.0, 10.7], base_b
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        turb = proc.calculate_turbulence(df, time_period=3)

    assert not caught
    assert np.all(np.isfinite(turb["turbulence"].to_numpy()))
    assert turb["turbulence"].iloc[9] > 0


def test_calculate_turbulence_handles_single_ticker_and_insufficient_window():
    proc = AlpacaProcessor(client=object())
    dates = pd.date_range("2024-07-01 09:30", periods=10, freq="min", tz="UTC")
    df_one = pd.DataFrame(
        [
            {"timestamp": dt, "tic": "AAA", "close": float(val)}
            for dt, val in zip(
                dates, [10.0, 11.0, 10.5, 11.2, 10.8, 0.0, 10.4, 10.9, 11.1, 10.7]
            )
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_one = proc.calculate_turbulence(df_one, time_period=3)

    assert not caught
    assert len(res_one) == 10
    assert np.all(np.isfinite(res_one["turbulence"].to_numpy()))

    df_sparse = _make_frame(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 11.0, 12.0, 13.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 21.0, 20.5, 22.0],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_sparse = proc.calculate_turbulence(df_sparse, time_period=3)

    assert not caught
    assert len(res_sparse) == 10
    assert np.all(np.isfinite(res_sparse["turbulence"].to_numpy()))


def test_turbulence_matches_sorted_timestamps_with_a_missing_quote():
    proc = AlpacaProcessor(client=object())
    bars = _make_frame(
        [10, 11, 10.5, 11.2, 10.8, 0, 10.4, 10.9, 11.1, 10.7],
        [20, 21, 19.5, 20.5, 20.2, 19.8, 20.1, 20.8, 20.4, 20.9],
    )
    expected = proc.calculate_turbulence(bars, time_period=3)
    assert expected.turbulence.iloc[5] > 0
    for frame in (bars.iloc[::-1], bars.sample(frac=1, random_state=2)):
        result = proc.calculate_turbulence(frame, time_period=3)
        pd.testing.assert_frame_equal(result, expected)


def test_turbulence_warmup_only_emits_observed_timestamps():
    proc = AlpacaProcessor(client=object())
    bars = _make_frame([10, 11], [20, 0])
    result = proc.calculate_turbulence(bars)
    assert result.timestamp.tolist() == list(bars.timestamp.unique())
    assert result.turbulence.tolist() == [0, 0]
