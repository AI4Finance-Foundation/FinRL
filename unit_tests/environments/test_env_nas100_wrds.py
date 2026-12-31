from __future__ import annotations

import numpy as np
import pytest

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


def test_buy_includes_transaction_cost_and_avoids_negative_cash():
    env = StockEnvNAS100(
        cwd=None,
        price_ary=np.full((3, 2), 100.0),
        tech_ary=np.zeros((3, 1)),
        turbulence_ary=np.zeros(3),
        initial_capital=30103.1,
        data_gap=1,
        if_eval=True,
        reward_scaling=1.0,
    )
    env.reset(seed=0)
    start_amount = env.amount
    start_stocks = env.stocks.copy()

    env.step(np.array([1.0, 1.0]))
    expected_cost = (100 + 99) * 100.0 * (1 + env.buy_cost_pct)
    assert env.amount == pytest.approx(start_amount - expected_cost)
    assert env.amount >= 0.0
    np.testing.assert_array_equal(env.stocks, start_stocks + np.array([100.0, 99.0]))

    # A subsequent buy when remaining cash is below one share's cost must not sell.
    cash_after_first_buy = env.amount
    env.step(np.array([0.2, 0.2]))
    assert env.amount == pytest.approx(cash_after_first_buy)
    np.testing.assert_array_equal(env.stocks, start_stocks + np.array([100.0, 99.0]))


def test_buy_never_sells_holdings_when_fee_exhausts_cash():
    env = StockEnvNAS100(
        cwd=None,
        price_ary=np.full((2, 2), 100.0),
        tech_ary=np.zeros((2, 1)),
        turbulence_ary=np.zeros(2),
        initial_capital=11055.0,
        data_gap=1,
        if_eval=True,
        reward_scaling=1.0,
    )
    env.reset(seed=0)
    start_amount = env.amount
    env.step(np.array([0.14, 0.14]))

    assert env.amount == pytest.approx(
        start_amount - 13 * 100.0 * (1 + env.buy_cost_pct)
    )
    np.testing.assert_array_equal(env.stocks, np.array([67.0, 40.0], dtype=np.float32))


def test_buy_skips_when_cash_is_non_positive():
    env = StockEnvNAS100(
        cwd=None,
        price_ary=np.full((2, 2), 100.0),
        tech_ary=np.zeros((2, 1)),
        turbulence_ary=np.zeros(2),
        initial_capital=10000.0,
        data_gap=1,
        if_eval=True,
        reward_scaling=1.0,
    )
    env.reset(seed=4)
    start_amount = env.amount
    start_stocks = env.stocks.copy()
    assert start_amount < 0.0

    env.step(np.array([0.2, 0.2]))
    assert env.amount == pytest.approx(start_amount)
    np.testing.assert_array_equal(env.stocks, start_stocks)
