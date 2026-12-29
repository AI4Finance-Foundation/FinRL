from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


@pytest.fixture
def panel():
    return pd.DataFrame(
        {
            "day": pd.date_range("2025-01-06", periods=4).repeat(2),
            "symbol": ["A", "B"] * 4,
            "close": [10, 20, 11, 23, 12, 24, 13, 27],
        }
    )


def _environment(data, tmp_path, **kwargs):
    return PortfolioOptimizationEnv(
        df=data,
        initial_amount=1000,
        features=["close"],
        time_column="day",
        tic_column="symbol",
        time_window=2,
        cwd=tmp_path,
        **kwargs,
    )


def test_rejects_missing_ticker_before_a_later_window_is_observed(panel, tmp_path):
    with pytest.raises(ValueError, match="2025-01-08.*B"):
        _environment(panel.drop(index=5), tmp_path)


def test_duplicate_ticker_cannot_hide_a_missing_one(panel, tmp_path):
    panel.loc[3, "symbol"] = "A"
    with pytest.raises(ValueError, match="2025-01-07.*A"):
        _environment(panel, tmp_path)


@pytest.mark.parametrize(
    ("key", "value"),
    [("day", pd.NaT), ("symbol", None), ("symbol", ""), ("symbol", "  ")],
)
def test_rejects_empty_keys_before_normalization(panel, tmp_path, key, value):
    def normalize(data):
        pytest.fail("Invalid panel reached normalization")

    panel.loc[panel[key] == panel[key].iloc[-1], key] = value
    with pytest.raises(ValueError, match=key):
        _environment(panel, tmp_path, normalize_df=normalize)


def test_complete_panel_advances_both_tickers_across_windows(panel, tmp_path):
    env = _environment(panel, tmp_path)
    state = env.reset()
    assert state.shape == (1, 2, 2)
    np.testing.assert_allclose(state[0], [[1, 11 / 10], [1, 23 / 20]])

    for end, expected in [
        ("2025-01-08", [[11 / 10, 12 / 11], [23 / 20, 24 / 23]]),
        ("2025-01-09", [[12 / 11, 13 / 12], [24 / 23, 27 / 24]]),
    ]:
        state, _, _, info = env.step([1, 0, 0])
        assert state.shape == (1, 2, 2)
        assert info["end_time"] == pd.Timestamp(end)
        np.testing.assert_allclose(state[0], expected)


@pytest.mark.parametrize(
    ("date_format", "options"),
    [("%m/%d/%Y", {}), ("%d/%m/%Y", {"time_format": "%d/%m/%Y"})],
)
def test_price_changes_across_years(panel, tmp_path, date_format, options):
    dates = pd.to_datetime(["2024-12-09", "2024-12-10", "2025-01-02", "2025-01-03"])
    panel["day"] = dates.strftime(date_format).repeat(2)
    env = _environment(panel, tmp_path, **options)

    # January prices must not enter the first observation in December.
    state = env.reset()
    np.testing.assert_allclose(state[0], [[1, 11 / 10], [1, 23 / 20]])

    _, reward, _, info = env.step([0, 1, 0])
    assert info["end_time"] == dates[2]
    np.testing.assert_allclose(info["price_variation"], [1, 12 / 11, 24 / 23])
    assert reward == pytest.approx(np.log(12 / 11))
