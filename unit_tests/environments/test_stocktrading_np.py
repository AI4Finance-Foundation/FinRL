from __future__ import annotations

from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from finrl.meta.env_stock_trading.env_stocktrading_np import StockTradingEnv


def test_training_does_not_create_random_positions_in_unlisted_assets():
    env = StockTradingEnv(
        {
            "price_array": np.array([[0, 20], [0, 20], [100, 20], [100, 20]]),
            "tech_array": np.zeros((4, 2)),
            "turbulence_array": np.zeros(4),
            "if_train": True,
        }
    )
    with patch(
        "finrl.meta.env_stock_trading.env_stocktrading_np.rd.randint",
        return_value=np.array([7, 7]),
    ):
        env.reset()
    assert_array_equal(env.stocks, [0, 7])
    _, pre_listing_reward, *_ = env.step(np.array([1.0, 0.0]))
    _, listing_reward, *_ = env.step(np.zeros(2))
    assert_array_equal(env.stocks, [0, 7])
    assert_array_equal([pre_listing_reward, listing_reward], [0, 0])
