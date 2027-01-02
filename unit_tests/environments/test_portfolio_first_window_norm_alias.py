from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def _sample_panel(extra_columns=None):
    dates = pd.date_range("2025-01-06", periods=5).strftime("%Y-%m-%d")
    data = {
        "date": list(dates) * 2,
        "tic": ["AAA"] * 5 + ["BBB"] * 5,
        "high": [12.0, 24.0, 48.0, 96.0, 192.0, 20.0, 25.0, 50.0, 100.0, 150.0],
        "low": [9.0, 18.0, 36.0, 72.0, 144.0, 15.0, 20.0, 40.0, 80.0, 100.0],
        "adj_close": [
            10.0,
            20.0,
            40.0,
            80.0,
            160.0,
            50.0,
            100.0,
            150.0,
            300.0,
            450.0,
        ],
    }
    if extra_columns:
        data.update(extra_columns)
    return pd.DataFrame(data)


@pytest.mark.parametrize(
    "normalize_df",
    ["by_first_time_window_value", "by_fist_time_window_value"],
)
def test_first_time_window_value_normalization_and_valuation(tmp_path, normalize_df):
    env = PortfolioOptimizationEnv(
        df=_sample_panel(),
        initial_amount=1000.0,
        features=["high", "low"],
        valuation_feature="adj_close",
        normalize_df=normalize_df,
        time_window=3,
        cwd=str(tmp_path),
    )

    state = env.reset()
    assert state.shape == (2, 2, 3)
    np.testing.assert_allclose(state[0, 0, :], [1.0, 1.0, 4.0], rtol=1e-6)
    np.testing.assert_allclose(state[0, 1, :], [1.0, 1.0, 2.5], rtol=1e-6)

    next_state, reward, _, info = env.step([0.0, 1.0, 0.0])
    np.testing.assert_allclose(next_state[0, 1, :], [1.0, 2.5, 4.0], rtol=1e-6)
    np.testing.assert_allclose(info["price_variation"], [1.0, 2.0, 2.0], rtol=1e-6)
    assert env._portfolio_value == pytest.approx(2000.0, rel=1e-6)
    assert reward == pytest.approx(np.log(2.0), rel=1e-6)


def test_first_time_window_value_with_time_window_one(tmp_path):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [10.0, 20.0, 40.0],
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=1000.0,
        features=["close"],
        normalize_df="by_first_time_window_value",
        time_window=1,
        cwd=str(tmp_path),
    )

    state = env.reset()
    np.testing.assert_allclose(state[0, 0, :], [1.0], rtol=1e-6)
    next_state, reward, _, info = env.step([0.0, 1.0])
    np.testing.assert_allclose(next_state[0, 0, :], [1.0], rtol=1e-6)
    np.testing.assert_allclose(info["price_variation"], [1.0, 2.0], rtol=1e-6)
    assert env._portfolio_value == pytest.approx(2000.0, rel=1e-6)
    assert reward == pytest.approx(np.log(2.0), rel=1e-6)


def test_by_first_time_window_value_preserves_existing_column_normalization(tmp_path):
    df = _sample_panel(
        {
            "first_time_window_value": [
                2.0,
                4.0,
                8.0,
                16.0,
                32.0,
                4.0,
                5.0,
                10.0,
                20.0,
                30.0,
            ]
        }
    )
    env = PortfolioOptimizationEnv(
        df=df,
        initial_amount=1000.0,
        features=["high", "low"],
        valuation_feature="adj_close",
        normalize_df="by_first_time_window_value",
        time_window=3,
        cwd=str(tmp_path),
    )

    state = env.reset()
    np.testing.assert_allclose(state[0, 0, :], [6.0, 6.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(state[0, 1, :], [5.0, 5.0, 5.0], rtol=1e-6)
    np.testing.assert_allclose(state[1, 0, :], [4.5, 4.5, 4.5], rtol=1e-6)
    np.testing.assert_allclose(state[1, 1, :], [3.75, 4.0, 4.0], rtol=1e-6)


def test_by_fist_prefixed_custom_column_does_not_conflict(tmp_path):
    df = _sample_panel(
        {
            "by_fist_time_window_value": [
                3.0,
                6.0,
                12.0,
                24.0,
                48.0,
                5.0,
                5.0,
                10.0,
                20.0,
                30.0,
            ]
        }
    )
    env = PortfolioOptimizationEnv(
        df=df,
        initial_amount=1000.0,
        features=["high", "low"],
        valuation_feature="adj_close",
        normalize_df="by_by_fist_time_window_value",
        time_window=3,
        cwd=str(tmp_path),
    )

    state = env.reset()
    np.testing.assert_allclose(state[0, 0, :], [4.0, 4.0, 4.0], rtol=1e-6)
    np.testing.assert_allclose(state[0, 1, :], [4.0, 5.0, 5.0], rtol=1e-6)
    np.testing.assert_allclose(state[1, 0, :], [3.0, 3.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(state[1, 1, :], [3.0, 4.0, 4.0], rtol=1e-6)


def test_unknown_by_column_still_raises_key_error(tmp_path):
    with pytest.raises(KeyError):
        PortfolioOptimizationEnv(
            df=_sample_panel(),
            initial_amount=1000.0,
            features=["high", "low"],
            normalize_df="by_nonexistent_column",
            time_window=3,
            cwd=str(tmp_path),
        )
