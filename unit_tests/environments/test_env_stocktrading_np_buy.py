from __future__ import annotations

import numpy as np
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_np import StockTradingEnv


def test_buy_with_negative_cash_does_not_short_or_credit_account():
    config = {
        "price_array": np.full((3, 10), 5000.0, dtype=np.float32),
        "tech_array": np.zeros((3, 10), dtype=np.float32),
        "turbulence_array": np.zeros(3, dtype=np.float32),
        "if_train": True,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=100_000.0,
        buy_cost_pct=1e-3,
        max_stock=100,
        min_stock_rate=0.1,
        initial_stocks=np.full(10, 5.0, dtype=np.float32),
    )
    # 50 or more shares at $5,000 always cost more than the starting capital.
    env.reset()
    amount_before = float(env.amount)
    stocks_before = env.stocks.copy()
    assert amount_before < 0.0
    assert stocks_before[0] > 0.0

    buy_action = np.array([1.0] + [0.0] * 9, dtype=np.float32)
    env.step(buy_action)

    np.testing.assert_array_equal(env.stocks, stocks_before)
    assert float(env.amount) == pytest.approx(amount_before, abs=1e-6)


def test_buy_after_float32_rounding_negative_cash_does_not_short():
    config = {
        "price_array": np.array(
            [[19.99, 100.0], [19.99, 100.0], [19.99, 100.0]], dtype=np.float32
        ),
        "tech_array": np.zeros((3, 2), dtype=np.float32),
        "turbulence_array": np.zeros(3, dtype=np.float32),
        "if_train": False,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=60.5697,
        buy_cost_pct=0.01,
        max_stock=100,
        min_stock_rate=0.1,
    )
    env.reset()
    env.step(np.array([1.0, 0.0], dtype=np.float32))
    amount_after_first_buy = float(env.amount)
    assert amount_after_first_buy < 0.0

    env.step(np.array([0.0, 1.0], dtype=np.float32))

    np.testing.assert_array_equal(env.stocks, np.array([3.0, 0.0], dtype=np.float32))
    assert float(env.amount) == pytest.approx(amount_after_first_buy, abs=1e-9)


def test_unaffordable_buy_preserves_cooldown():
    config = {
        "price_array": np.full((4, 1), 100.0, dtype=np.float32),
        "tech_array": np.zeros((4, 1), dtype=np.float32),
        "turbulence_array": np.zeros(4, dtype=np.float32),
        "if_train": False,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=50.0,
        buy_cost_pct=1e-3,
        max_stock=100,
        min_stock_rate=0.1,
    )
    env.reset()
    env.step(np.array([1.0], dtype=np.float32))
    env.step(np.array([1.0], dtype=np.float32))
    env.step(np.array([1.0], dtype=np.float32))

    np.testing.assert_array_equal(env.stocks, np.array([0.0], dtype=np.float32))
    assert float(env.amount) == pytest.approx(50.0)
    np.testing.assert_array_equal(
        env.stocks_cool_down, np.array([3.0], dtype=np.float32)
    )
