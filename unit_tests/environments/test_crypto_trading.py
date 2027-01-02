from __future__ import annotations

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from finrl.meta.env_cryptocurrency_trading.env_btc_ccxt import BitcoinEnv
from finrl.meta.env_cryptocurrency_trading.env_multiple_crypto import CryptoEnv


def _bitcoin_env(price=100.0, fee=0.001):
    env = BitcoinEnv(
        price_ary=np.full((3, 1), price),
        tech_ary=np.zeros((3, 7)),
        time_frequency=1,
        initial_account=100.0,
        transaction_fee_percent=fee,
    )
    env.reset()
    return env


@pytest.mark.parametrize("fee", [0.0, 0.001, 0.01])
def test_bitcoin_buy_includes_fees_in_cash_limit(fee):
    env = _bitcoin_env(fee=fee)
    buy = np.array([1.0], dtype=np.float32)
    env.step(buy)

    assert env.account == 0.0
    assert env.stocks == pytest.approx(1 / (1 + fee))

    # A second buy without cash must not reduce the position.
    holdings = env.stocks
    env.step(buy)
    assert env.account == 0.0
    assert env.stocks == holdings


def test_bitcoin_affordable_buy_preserves_requested_quantity():
    env = _bitcoin_env()
    env.step(np.array([0.25], dtype=np.float32))

    assert env.stocks == pytest.approx(0.25)
    assert env.account == pytest.approx(74.975)


def test_bitcoin_buy_skips_zero_price():
    env = _bitcoin_env(price=0.0)
    env.step(np.array([1.0], dtype=np.float32))

    assert env.account == 100.0
    assert env.stocks == 0.0


@pytest.mark.parametrize("env_class", [BitcoinEnv, CryptoEnv])
def test_crypto_env_completes_and_resets_episode(env_class):
    prices = np.array([[100.0], [101.0], [110.0], [120.0], [130.0]])
    if env_class is BitcoinEnv:
        trading_env = BitcoinEnv(
            price_ary=prices, tech_ary=np.zeros((len(prices), 7)), time_frequency=1
        )
        steps = len(prices) - 1
    else:
        trading_env = CryptoEnv(
            {"price_array": prices, "tech_array": np.zeros_like(prices)}, lookback=2
        )
        steps = len(prices) - 2

    env = DummyVecEnv([lambda: trading_env])
    try:
        initial = env.reset()
        action = np.ones((1, 1), dtype=np.float32)
        for step in range(steps):
            obs, rewards, done, info = env.step(action)
            assert bool(done[0]) == (step == steps - 1)

        assert rewards[0] > 0
        assert trading_env.observation_space.contains(info[0]["terminal_observation"])
        np.testing.assert_array_equal(obs, initial)

        for _ in range(steps):
            _, rewards, done, _ = env.step(np.zeros_like(action))
            assert rewards[0] == 0
        assert done[0]
    finally:
        env.close()


def _multi_crypto_env(prices, initial_capital=1e9):
    prices = np.asarray(prices)
    return CryptoEnv(
        {"price_array": prices, "tech_array": np.zeros((len(prices), 1))},
        initial_capital=initial_capital,
    )


@pytest.mark.parametrize(
    "price, coins",
    [
        (47046.73, 1),
        (47046.7, 1),
        (47046, 1),
        (3423.85, 10),
        (1000.0, 10),
        (1.0, 1e4),
        (1.23456789, 1e4),
        (0.2773, 1e5),
        (0.123456, 1e5),
        (0.00000684, 1e10),
    ],
)
def test_multi_crypto_action_follows_price_not_its_digits(price, coins):
    env = _multi_crypto_env([[price]] * 3)
    env.step(np.array([1.0]))

    assert env.stocks[0] == pytest.approx(coins)
    assert 1e9 - env.cash == pytest.approx(coins * price * 1.001)

    env.step(np.array([-0.25]))
    assert env.stocks[0] == pytest.approx(0.75 * coins)


def test_multi_crypto_action_scale_skips_missing_first_prices():
    env = _multi_crypto_env([[0.0, 20.0, 0.0], [300.0, 20.0, 0.0], [5000.0, 20.0, 0.0]])
    env.step(np.array([1.0, 1.0, 1.0]))

    assert env.stocks == pytest.approx([100.0, 1000.0, 0.0])
    assert 1e9 - env.cash == pytest.approx((100 * 300 + 1000 * 20) * 1.001)


def test_multi_crypto_affordable_fraction_of_a_coin_is_bought():
    env = _multi_crypto_env([[60000.0]] * 2, initial_capital=50000.0)
    env.step(np.array([0.5]))

    assert env.stocks[0] == pytest.approx(0.5)
    assert env.cash == pytest.approx(50000 - 30000 * 1.001)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("price", [60000.0, 47046.73, 3423.85, 0.2773, 0.00000684])
def test_multi_crypto_purchase_limited_by_cash_spends_all_of_it(price, dtype):
    prices = np.full((4, 1), price, dtype=dtype)
    env = _multi_crypto_env(prices, initial_capital=5000.0)
    env.step(np.array([1.0]))

    coins = env.stocks[0]
    assert coins == pytest.approx(5000 / (price * 1.001))
    assert env.cash == pytest.approx(0.0, abs=1e-2)
    assert env.cash >= 0

    # Without cash, further purchases must not reduce the position.
    for _ in range(2):
        env.step(np.array([1.0]))
        assert env.stocks[0] >= coins
        assert env.cash >= 0


def test_bitcoin_sell_skips_zero_price():
    prices = np.array([[100.0], [0.0], [100.0]])
    env = BitcoinEnv(
        price_ary=prices,
        tech_ary=np.zeros((3, 7)),
        time_frequency=1,
        initial_account=1000.0,
        transaction_fee_percent=0.001,
    )
    env.reset()
    env.step(np.array([5.0], dtype=np.float32))
    assert env.account == pytest.approx(499.5)
    assert env.stocks == pytest.approx(5.0)

    # A sell order during a missing (0.0) price bar must be skipped without dividing by zero.
    env.step(np.array([-1.0], dtype=np.float32))
    assert env.account == pytest.approx(499.5)
    assert env.stocks == pytest.approx(5.0)
    assert env.total_asset == pytest.approx(999.5)


def test_bitcoin_sell_skips_zero_price_when_total_asset_is_zero():
    prices = np.array([[100.0], [0.0], [0.0], [100.0]])
    env = BitcoinEnv(
        price_ary=prices,
        tech_ary=np.zeros((4, 7)),
        time_frequency=1,
        initial_account=1000.0,
        transaction_fee_percent=0.001,
    )
    env.reset()
    env.step(np.array([10.0], dtype=np.float32))
    env.step(np.array([0.0], dtype=np.float32))
    assert env.total_asset == 0.0
    holdings = env.stocks

    env.step(np.array([-1.0], dtype=np.float32))
    assert env.account == 0.0
    assert env.stocks == pytest.approx(holdings)
    assert env.total_asset == pytest.approx(holdings * 100.0)


def test_multi_crypto_missing_price_keeps_the_last_known_value():
    first = [100.0, 100.0, 104.0, 0.0, 0.0, 110.0, 110.0]
    second = [20.0, 20.0, 20.0, 21.0, 21.0, 21.0, 21.0]
    env = _multi_crypto_env(np.column_stack([first, second]))
    env.reset()
    env.step(np.array([1.0, 1.0]))  # 100 coins at 100 and 1000 coins at 20
    env.step(np.zeros(2))  # the first coin rises to 104
    wealth = env.total_asset

    # Only the second coin moves while the first has no price.
    _, reward, _, _, _ = env.step(np.zeros(2))
    assert reward == pytest.approx(1000 * 2**-16)
    assert env.total_asset == pytest.approx(wealth + 1000, rel=0, abs=1e-3)
    _, reward, _, _, _ = env.step(np.zeros(2))
    assert reward == 0

    # The move of the first coin counts when its price is back.
    _, reward, _, _, _ = env.step(np.zeros(2))
    assert reward == pytest.approx(600 * 2**-16)
    assert env.total_asset == pytest.approx(wealth + 1600, rel=0, abs=1e-3)


def test_multi_crypto_episode_can_end_with_a_missing_price():
    env = _multi_crypto_env([[100.0], [100.0], [0.0]])
    for _ in range(2):  # the second episode must not inherit anything
        env.reset()
        env.step(np.array([1.0]))
        _, _, done, _, _ = env.step(np.zeros(1))

        assert done
        assert env.total_asset == pytest.approx(1e9 - 100 * 100 * 0.001, abs=1e-3)
        assert env.episode_return == pytest.approx(1 - 1e-8, abs=1e-12)
