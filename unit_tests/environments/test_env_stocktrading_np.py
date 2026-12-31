from __future__ import annotations

import numpy as np

from finrl.meta.env_stock_trading.env_stocktrading_np import StockTradingEnv


def test_buy_leaves_room_for_transaction_cost():
    config = {
        "price_array": np.array([[100.0], [100.0]]),
        "tech_array": np.zeros((2, 1)),
        "turbulence_array": np.zeros(2),
        "if_train": False,
    }
    env = StockTradingEnv(config, initial_capital=1000)
    env.reset()
    env.step(np.array([1.0]))
    assert env.stocks[0] == 9
    assert env.amount >= 0


def test_reset_seed_reproduces_initial_state_without_touching_global_rng():
    config = {
        "price_array": np.array([[100.0, 50.0], [101.0, 51.0]], dtype=np.float32),
        "tech_array": np.zeros((2, 2), dtype=np.float32),
        "turbulence_array": np.zeros(2, dtype=np.float32),
        "if_train": True,
    }
    env = StockTradingEnv(config=config, initial_capital=1_000_000.0)

    np.random.seed(999)
    global_state_before = np.random.get_state()

    obs1, _ = env.reset(seed=42)
    stocks1 = env.stocks.copy()
    amount1 = env.amount
    total_asset1 = env.total_asset

    obs2, _ = env.reset(seed=42)
    stocks2 = env.stocks.copy()
    amount2 = env.amount
    total_asset2 = env.total_asset

    global_state_after = np.random.get_state()
    assert global_state_before[2] == global_state_after[2]
    np.testing.assert_array_equal(global_state_before[1], global_state_after[1])
    np.testing.assert_array_equal(obs1, obs2)
    np.testing.assert_array_equal(stocks1, stocks2)
    assert amount1 == amount2
    assert total_asset1 == total_asset2
