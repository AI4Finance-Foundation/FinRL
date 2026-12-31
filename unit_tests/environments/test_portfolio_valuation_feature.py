from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def test_default_valuation_feature_outside_features_uses_return_ratio(tmp_path):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "tic": ["AAA", "AAA", "AAA"],
            "high": [102.0, 106.0, 111.0],
            "low": [98.0, 101.0, 105.0],
            "close": [100.0, 104.0, 108.0],
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["high", "low"],
        time_window=1,
        cwd=str(tmp_path),
    )
    state = env.reset()
    assert state.shape == (2, 1, 1)

    _, reward, _, info = env.step([0.0, 1.0])
    np.testing.assert_allclose(info["price_variation"], [1.0, 1.04], rtol=1e-6)
    assert info["price_variation"].dtype == np.float32
    assert env._portfolio_value == pytest.approx(10400.0, rel=1e-6)
    assert reward == pytest.approx(np.log(1.04), rel=1e-6)

    _, reward2, _, info2 = env.step([0.0, 1.0])
    np.testing.assert_allclose(
        info2["price_variation"], [1.0, 108.0 / 104.0], rtol=1e-6
    )
    assert env._portfolio_value == pytest.approx(10800.0, rel=1e-6)
    assert reward2 == pytest.approx(np.log(108.0 / 104.0), rel=1e-6)


def test_explicit_valuation_feature_outside_features_with_none_and_column_norm(
    tmp_path,
):
    for normalize_df in (None, "by_adj_close"):
        data = pd.DataFrame(
            {
                "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
                "tic": ["AAA", "AAA", "AAA"],
                "high": [51.0, 57.0, 62.0],
                "low": [49.0, 53.0, 58.0],
                "adj_close": [50.0, 55.0, 60.5],
            }
        )
        env = PortfolioOptimizationEnv(
            df=data,
            initial_amount=1000.0,
            features=["high", "low"],
            valuation_feature="adj_close",
            normalize_df=normalize_df,
            time_window=1,
            cwd=str(tmp_path),
        )
        env.reset()
        env.step([0.0, 1.0])
        np.testing.assert_allclose(env._price_variation, [1.0, 1.1], rtol=1e-6)
        assert env._portfolio_value == pytest.approx(1100.0, rel=1e-6)


def test_valuation_feature_outside_features_with_portfolio_subset(tmp_path):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-06", "2025-01-07"],
            "tic": ["AAA", "AAA", "BBB", "BBB"],
            "high": [11.0, 12.0, 21.0, 24.0],
            "low": [9.0, 9.5, 19.0, 20.0],
            "adj_close": [200.0, 250.0, 100.0, 120.0],
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["high", "low"],
        valuation_feature="adj_close",
        tics_in_portfolio=["BBB"],
        time_window=1,
        cwd=str(tmp_path),
    )
    state = env.reset()
    assert state.shape == (2, 2, 1)

    env.step([0.0, 1.0])
    np.testing.assert_allclose(env._price_variation, [1.0, 1.2], rtol=1e-6)
    assert env._portfolio_value == pytest.approx(12000.0, rel=1e-6)
