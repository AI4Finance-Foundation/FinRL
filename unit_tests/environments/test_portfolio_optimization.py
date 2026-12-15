from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def _flat_price_env(tmp_path, comission_fee_pct):
    data = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-06", periods=4).strftime("%Y-%m-%d"),
            "tic": ["AAA"] * 4,
            "close": [100.0] * 4,
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        time_window=1,
        comission_fee_model="wvm",
        comission_fee_pct=comission_fee_pct,
        cwd=str(tmp_path),
    )
    env.reset()
    return env


@pytest.mark.parametrize(
    ("comission_fee_pct", "stock_weight", "expected_value"),
    [
        # 25% of 10,000 bought: the fee is 0.1% of 2,500
        (0.001, 0.25, 9997.5),
        # no commission: nothing is deducted
        (0.0, 0.25, 10000.0),
        # 75% of 10,000 bought: the fee is 0.1% of 7,500
        (0.001, 0.75, 9992.5),
    ],
)
def test_wvm_fee_is_commission_rate_times_turnover(
    tmp_path, comission_fee_pct, stock_weight, expected_value
):
    env = _flat_price_env(tmp_path, comission_fee_pct)

    env.step([1 - stock_weight, stock_weight])

    assert env._portfolio_value == pytest.approx(expected_value)
    # the trade is made instead of falling back to the previous (all cash) weights
    assert env._final_weights[-1][1] == pytest.approx(
        stock_weight * 10000.0 / expected_value
    )
