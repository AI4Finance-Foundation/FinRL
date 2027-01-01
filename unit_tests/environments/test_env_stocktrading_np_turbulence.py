from __future__ import annotations

import numpy as np
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_np import StockTradingEnv


def test_turbulence_liquidation_skips_zero_price_positions():
    config = {
        "price_array": np.array(
            [[100.0, 50.0], [0.0, 50.0], [100.0, 50.0]], dtype=np.float32
        ),
        "tech_array": np.zeros((3, 2), dtype=np.float32),
        "turbulence_array": np.array([0.0, 120.0, 0.0], dtype=np.float32),
        "if_train": False,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=10_000.0,
        initial_stocks=np.array([10.0, 10.0], dtype=np.float32),
        sell_cost_pct=1e-3,
        turbulence_thresh=99.0,
    )
    env.reset()

    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert float(env.amount) == pytest.approx(10_499.5)
    np.testing.assert_array_equal(env.stocks, np.array([10.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(
        env.stocks_cool_down, np.array([1.0, 0.0], dtype=np.float32)
    )
    assert float(env.total_asset) == pytest.approx(10_499.5)

    env.step(np.array([0.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(env.stocks, np.array([10.0, 0.0], dtype=np.float32))
    assert float(env.total_asset) == pytest.approx(11_499.5)


def test_turbulence_liquidation_preserves_holdings_and_cooldown_when_no_tradable_shares():
    config = {
        "price_array": np.array(
            [[100.0, 50.0], [0.0, 50.0], [100.0, 50.0]], dtype=np.float32
        ),
        "tech_array": np.zeros((3, 2), dtype=np.float32),
        "turbulence_array": np.array([0.0, 120.0, 0.0], dtype=np.float32),
        "if_train": False,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=10_000.0,
        initial_stocks=np.array([10.0, 0.0], dtype=np.float32),
        sell_cost_pct=1e-3,
        turbulence_thresh=99.0,
    )
    env.reset()

    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert float(env.amount) == pytest.approx(10_000.0)
    np.testing.assert_array_equal(env.stocks, np.array([10.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(
        env.stocks_cool_down, np.array([1.0, 1.0], dtype=np.float32)
    )

    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert float(env.total_asset) == pytest.approx(11_000.0)


def test_turbulence_liquidation_preserves_float64_proceeds_precision():
    price0 = float(np.float32(5000.37))
    expected_proceeds = 10_000.0 * price0 * 0.999
    config = {
        "price_array": np.array(
            [[5000.37, 100.0], [5000.37, 0.0], [5000.37, 100.0]], dtype=np.float32
        ),
        "tech_array": np.zeros((3, 2), dtype=np.float32),
        "turbulence_array": np.array([0.0, 120.0, 0.0], dtype=np.float32),
        "if_train": False,
    }
    env = StockTradingEnv(
        config=config,
        initial_capital=10_000.0,
        initial_stocks=np.array([10_000.0, 5.0], dtype=np.float32),
        sell_cost_pct=1e-3,
        turbulence_thresh=99.0,
    )
    env.reset()

    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert float(env.amount) == pytest.approx(10_000.0 + expected_proceeds, abs=1e-4)
    np.testing.assert_array_equal(env.stocks, np.array([0.0, 5.0], dtype=np.float32))
    np.testing.assert_array_equal(
        env.stocks_cool_down, np.array([0.0, 1.0], dtype=np.float32)
    )
