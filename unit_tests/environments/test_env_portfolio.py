from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_allocation.env_portfolio import StockPortfolioEnv


def make_env(days, daily_rise, transaction_cost_pct):
    stock_dim = 2
    data = pd.DataFrame(
        [
            {
                "date": f"2024-01-{day + 1:02d}",
                "tic": f"STOCK{stock}",
                "close": 100.0 * (1 + daily_rise) ** day,
                "cov_list": np.eye(stock_dim),
                "indicator": 0.0,
            }
            for day in range(days)
            for stock in range(stock_dim)
        ],
        index=np.repeat(np.arange(days), stock_dim),
    )
    return StockPortfolioEnv(
        df=data,
        stock_dim=stock_dim,
        hmax=100,
        initial_amount=10_000,
        transaction_cost_pct=transaction_cost_pct,
        reward_scaling=1.0,
        state_space=stock_dim,
        action_space=stock_dim,
        tech_indicator_list=["indicator"],
    )


def test_rebalance_is_charged_on_the_value_traded():
    env = make_env(days=3, daily_rise=0.0, transaction_cost_pct=0.001)
    env.reset()

    env.step(np.array([0.0, 0.0]))
    assert env.portfolio_value == pytest.approx(10_000)

    env.step(np.array([1.0, 0.0]))
    # The weights move from 50/50 to about 73.11/26.89: about $2,311 is sold and
    # as much is bought.
    assert env.portfolio_value == pytest.approx(9_995.38, abs=0.01)
    assert env.portfolio_return_memory[-1] == pytest.approx(-0.000462, abs=1e-6)


@pytest.mark.parametrize("transaction_cost_pct", [0.0, 0.001, 0.003])
def test_cost_grows_with_turnover(transaction_cost_pct):
    env = make_env(
        days=22, daily_rise=0.0002, transaction_cost_pct=transaction_cost_pct
    )
    env.reset()

    for step in range(21):
        env.step(np.array([1.0, 0.0] if step % 2 == 0 else [0.0, 1.0]))

    # Softmax turns [1, 0] into weights w and 1 - w. The first step trades
    # 2 * (w - 0.5) of the value away from the equal start, and each of the
    # other 20 trades 2 * (2w - 1) between the two stocks.
    w = np.exp(1) / (np.exp(1) + 1)
    first, later = 2 * (w - 0.5), 2 * (2 * w - 1)
    expected = (
        10_000
        * 1.0002**21
        * (1 - transaction_cost_pct * first)
        * (1 - transaction_cost_pct * later) ** 20
    )
    assert env.portfolio_value == pytest.approx(expected)


def test_holding_the_same_weights_costs_nothing():
    env = make_env(days=6, daily_rise=0.0002, transaction_cost_pct=0.003)
    env.reset()

    for _ in range(5):
        env.step(np.array([0.0, 0.0]))

    assert env.portfolio_value == pytest.approx(10_000 * 1.0002**5)
