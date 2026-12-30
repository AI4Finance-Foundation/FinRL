from __future__ import annotations

import numpy as np

from finrl.meta.env_stock_trading.env_nas100_wrds import StockEnvNAS100


def make_env():
    return StockEnvNAS100(
        cwd=None,
        price_ary=np.array([[10.0, 20.0], [11.0, 20.0]]),
        tech_ary=np.zeros((2, 1)),
        turbulence_ary=np.zeros(2),
        initial_stocks=np.array([2, 0]),
        data_gap=1,
        if_eval=True,
        reward_scaling=1.0,
    )


def test_reset_starts_a_new_episode_after_the_last_step():
    env = make_env()
    state = env.reset()
    assert state.shape == (env.state_dim,)

    next_state, reward, done, _ = env.step(np.zeros(env.action_dim))
    assert next_state.shape == state.shape
    assert done
    np.testing.assert_allclose(reward, env.stocks[0])
    assert env.episode_return > 1

    env.reset()
    assert env.day == 0
    assert env.gamma_reward == 0
    assert env.episode_return == 0


def test_reset_seed_replays_starting_portfolios_independently():
    env = make_env()
    other = make_env()
    first = env.reset(seed=0)
    second = env.reset()
    assert not np.array_equal(first, second)

    np.testing.assert_array_equal(env.reset(seed=0), first)
    other.reset(seed=1)
    np.testing.assert_array_equal(env.reset(), second)
