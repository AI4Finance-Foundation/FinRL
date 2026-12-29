from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


@pytest.mark.parametrize(
    "features", [["close", "high", "low"], ["low", "high", "close"]]
)
def test_normalize_by_original_close_for_every_feature(tmp_path, features):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07"],
            "tic": ["A", "A"],
            "close": [10.0, 20.0],
            "high": [12.0, 22.0],
            "low": [9.0, 16.0],
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=1000,
        normalize_df="by_close",
        features=features,
        time_window=2,
        cwd=tmp_path,
        new_gym_api=True,
    )

    state, info = env.reset()
    expected = data[features].div(data["close"], axis=0).to_numpy().T
    np.testing.assert_allclose(state[:, 0, :], expected)
    np.testing.assert_allclose(info["price_variation"], [1.0, 2.0])
