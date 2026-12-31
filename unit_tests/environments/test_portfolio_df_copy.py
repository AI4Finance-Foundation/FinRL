from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def test_order_df_false_with_column_normalization_does_not_mutate_caller_df(tmp_path):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [100.0, 110.0, 121.0],
            "high": [105.0, 115.5, 127.05],
        }
    )
    expected = data.copy(deep=True)

    env_norm = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close", "high"],
        order_df=False,
        normalize_df="by_close",
        time_window=2,
        cwd=str(tmp_path),
    )
    pd.testing.assert_frame_equal(data, expected)

    # Reusing the original dataframe for a second unnormalized env must still see raw prices.
    env_raw = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        order_df=False,
        normalize_df=None,
        time_window=2,
        cwd=str(tmp_path),
    )
    state_norm = env_norm.reset()
    state_raw = env_raw.reset()
    np.testing.assert_allclose(state_norm[0, 0, :], [1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(state_raw[0, 0, :], [100.0, 110.0], rtol=1e-6)
    pd.testing.assert_frame_equal(data, expected)


def test_order_df_false_with_custom_inplace_normalizer_does_not_mutate_caller_df(
    tmp_path,
):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [100.0, 110.0, 121.0],
        }
    )
    expected = data.copy(deep=True)

    def scale_inplace(frame):
        frame["close"] = frame["close"] / 100.0
        return frame

    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        order_df=False,
        normalize_df=scale_inplace,
        time_window=2,
        cwd=str(tmp_path),
    )
    state = env.reset()
    np.testing.assert_allclose(state[0, 0, :], [1.0, 1.1], rtol=1e-6)
    pd.testing.assert_frame_equal(data, expected)


@pytest.mark.parametrize("order_df", [False, True])
def test_preprocessing_never_mutates_caller_df(tmp_path, order_df):
    data = pd.DataFrame(
        {
            "date": ["2025-01-08", "2025-01-06", "2025-01-07"],
            "tic": ["AAA", "AAA", "AAA"],
            "close": [121.0, 100.0, 110.0],
        }
    )
    expected = data.copy(deep=True)

    PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        order_df=order_df,
        normalize_df=None,
        time_window=2,
        cwd=str(tmp_path),
    )
    pd.testing.assert_frame_equal(data, expected)
