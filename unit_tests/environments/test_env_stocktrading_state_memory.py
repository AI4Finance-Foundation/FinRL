from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


def _make_env(prices: np.ndarray) -> StockTradingEnv:
    n_days, n_stocks = prices.shape
    rows = [
        {
            "date": f"2020-01-{day + 1:02d}",
            "tic": f"S{stock}",
            "close": float(prices[day, stock]),
            "macd": 0.0,
        }
        for day in range(n_days)
        for stock in range(n_stocks)
    ]
    df = pd.DataFrame(rows)
    df.index = df["date"].factorize()[0]
    return StockTradingEnv(
        df=df,
        stock_dim=n_stocks,
        hmax=100,
        initial_amount=10_000,
        num_stock_shares=[0] * n_stocks,
        buy_cost_pct=[0.0] * n_stocks,
        sell_cost_pct=[0.0] * n_stocks,
        reward_scaling=1.0,
        state_space=1 + 3 * n_stocks,
        action_space=n_stocks,
        tech_indicator_list=["macd"],
    )


def test_save_state_memory_single_stock_after_reset():
    prices = np.array([[50.0], [60.0], [70.0], [80.0]])
    env = _make_env(prices)

    env.reset()
    env.step(np.array([0.2]))  # buy 20 shares -> cash 9000
    env.step(np.array([0.0]))
    first = env.save_state_memory()
    assert len(first) == 2
    assert first["states"].iloc[-1][0] == 9000

    env.reset()
    assert env.state_memory == []

    env.step(np.array([0.1]))  # buy 10 shares -> cash 9500
    env.step(np.array([0.0]))
    env.step(np.array([0.0]))
    second = env.save_state_memory()
    assert len(second) == 3
    assert second["date"].tolist() == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert [row[0] for row in second["states"]] == [9500, 9500, 9500]
    assert [row[2] for row in second["states"]] == [10, 10, 10]


def test_save_state_memory_multi_stock_after_reset():
    prices = np.array([[50.0, 20.0], [55.0, 22.0], [60.0, 25.0]])
    env = _make_env(prices)

    env.reset()
    env.step(np.array([0.2, 0.1]))  # buy 20 S0, 10 S1 -> cash 8800
    env.step(np.array([0.0, 0.0]))
    first = env.save_state_memory()
    assert len(first) == 2
    assert first.iloc[:, 0].tolist() == [8800, 8800]

    env.reset()
    assert env.state_memory == []

    env.step(np.array([0.1, 0.5]))  # buy 10 S0, 50 S1 -> cash 8500
    env.step(np.array([0.0, 0.0]))
    second = env.save_state_memory()
    assert len(second) == 2
    assert list(second.index) == ["2020-01-01", "2020-01-02"]
    assert second.iloc[:, 0].tolist() == [8500, 8500]
    assert second.iloc[:, 3].tolist() == [10, 10]
    assert second.iloc[:, 4].tolist() == [50, 50]


def test_state_memory_does_not_accumulate_across_episodes():
    prices = np.array([[50.0, 20.0], [51.0, 21.0], [52.0, 22.0]])
    env = _make_env(prices)
    actions = np.array([0.0, 0.0])

    for _ in range(5):
        env.reset()
        env.step(actions)
        env.step(actions)
        assert len(env.state_memory) == 2
