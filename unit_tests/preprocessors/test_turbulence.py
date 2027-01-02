from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.preprocessor.preprocessors import FeatureEngineer


def test_short_turbulence_history_counts_dates_not_ticker_rows():
    data = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=251), ["AAA", "BBB"]],
        names=["date", "tic"],
    ).to_frame(index=False)
    data["close"] = 100.0

    with pytest.warns(UserWarning, match="252 trading dates"):
        result = FeatureEngineer().add_turbulence(data)

    pd.testing.assert_frame_equal(result, data.assign(turbulence=0))


def test_turbulence_calculation_still_starts_after_warmup():
    data = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=256),
            "tic": "AAA",
            "close": range(100, 356),
        }
    )

    result = FeatureEngineer().calculate_turbulence(data)

    pd.testing.assert_series_equal(result["date"], data["date"])
    assert result["turbulence"].iloc[:252].eq(0).all()
    assert result["turbulence"].iloc[-1] > 0


def _sample_two_ticker_history(n_days: int = 260) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
    rng = np.random.default_rng(42)
    prices_a = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=n_days))
    prices_b = 200.0 + np.cumsum(rng.normal(0.0, 1.5, size=n_days))
    rows = []
    for date_str, pa, pb in zip(dates, prices_a, prices_b):
        rows.append({"date": date_str, "tic": "AAA", "close": float(pa)})
        rows.append({"date": date_str, "tic": "BBB", "close": float(pb)})
    return pd.DataFrame(rows)


def test_calculate_turbulence_is_invariant_to_descending_input_order():
    asc = _sample_two_ticker_history()
    desc = asc.sort_values("date", ascending=False).reset_index(drop=True)
    fe = FeatureEngineer()

    expected = fe.calculate_turbulence(asc)
    actual = fe.calculate_turbulence(desc)
    added = fe.add_turbulence(desc)

    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_series_equal(
        added["turbulence"].reset_index(drop=True),
        asc.merge(expected, on="date")["turbulence"],
        check_names=False,
    )
    assert expected["turbulence"].iloc[-1] == pytest.approx(4.623216211354316)


def test_calculate_turbulence_handles_ticker_grouped_missing_date():
    asc = _sample_two_ticker_history()
    first_date = asc["date"].iloc[0]
    by_tic_missing = asc.sort_values(["tic", "date"])
    by_tic_missing = by_tic_missing[
        ~((by_tic_missing["tic"] == "AAA") & (by_tic_missing["date"] == first_date))
    ].reset_index(drop=True)
    fe = FeatureEngineer()

    expected = fe.calculate_turbulence(asc)
    actual = fe.calculate_turbulence(by_tic_missing)

    pd.testing.assert_frame_equal(actual, expected)


def test_calculate_turbulence_handles_unsorted_tz_aware_dates():
    asc = _sample_two_ticker_history()
    asc["date"] = pd.to_datetime(asc["date"]).dt.tz_localize("UTC")
    desc = asc.sort_values("date", ascending=False).reset_index(drop=True)
    fe = FeatureEngineer()

    expected = fe.calculate_turbulence(asc)
    actual = fe.calculate_turbulence(desc)

    pd.testing.assert_frame_equal(actual, expected)
