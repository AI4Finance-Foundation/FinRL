from __future__ import annotations

import numpy as np

from finrl.meta.env_stock_trading.env_nas100_wrds import StockEnvNAS100


def test_init_loads_price_tech_and_turbulence_arrays_from_cwd(tmp_path):
    prices = np.full((528026, 2), [10.0, 20.0], dtype=np.float32)
    prices[50000] = [11.0, 20.0]
    prices[100000] = [12.0, 20.0]
    tech = np.zeros((528026, 3), dtype=np.float32)
    tech[50000] = [1.0, 2.0, 3.0]
    turb = np.zeros(1358, dtype=np.float32)
    turb[388] = 40.0

    np.save(tmp_path / "price_ary.npy", prices)
    np.save(tmp_path / "tech_ary.npy", tech)
    np.save(tmp_path / "turb_ary.npy", turb)

    env = StockEnvNAS100(
        cwd=str(tmp_path),
        data_gap=50000,
        if_eval=True,
        reward_scaling=1.0,
    )

    assert env.price_ary.shape == (5, 2)
    assert env.tech_ary.shape == (5, 3)
    assert env.turbulence_ary.shape == (5,)
    assert env.state_dim == 1 + 2 + 3 * 2 + 3
    np.testing.assert_array_equal(
        env.price_ary[1], np.array([11.0, 20.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        env.price_ary[2], np.array([12.0, 20.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        env.tech_ary[1], np.array([1.0, 2.0, 3.0], dtype=np.float32) * 2**-7
    )
    np.testing.assert_array_equal(
        env.turbulence_bool,
        np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    )

    state = env.reset(seed=0)
    assert state.shape == (env.state_dim,)
    next_state, _, done, _ = env.step(np.zeros(env.action_dim))
    assert next_state.shape == state.shape
    assert not done
