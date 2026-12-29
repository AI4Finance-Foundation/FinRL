from __future__ import annotations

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
