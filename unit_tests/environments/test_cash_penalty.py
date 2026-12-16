from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from finrl.meta.env_stock_trading.env_stocktrading_cashpenalty import (
    StockTradingEnvCashpenalty,
)
from finrl.meta.env_stock_trading.env_stocktrading_stoploss import (
    StockTradingEnvStopLoss,
)


@pytest.mark.parametrize(
    "env_class", [StockTradingEnvCashpenalty, StockTradingEnvStopLoss]
)
def test_dummy_vec_env_completes_episode(env_class):
    data = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "tic": ["AAA"] * 3,
            "open": [10.0] * 3,
            "close": [10.0] * 3,
            "high": [10.0] * 3,
            "low": [10.0] * 3,
            "volume": [100] * 3,
        }
    )
    env = DummyVecEnv([lambda: env_class(df=data, random_start=False)])
    try:
        initial_obs = env.reset()
        assert initial_obs.dtype == env.observation_space.dtype
        action = np.zeros((1, 1), dtype=np.float32)
        for _ in range(2):
            obs, _, done, _ = env.step(action)
            assert obs.dtype == env.observation_space.dtype
            assert not done[0]

        obs, _, done, info = env.step(action)
        assert done[0]
        assert obs.dtype == env.observation_space.dtype
        assert info[0]["environment/completed_steps"] == 2
        np.testing.assert_array_equal(obs, initial_obs)
    finally:
        env.close()


@pytest.mark.parametrize(
    "env_class", [StockTradingEnvCashpenalty, StockTradingEnvStopLoss]
)
@pytest.mark.parametrize("final_close, expected_assets", [(94, 9700), (110, 10500)])
def test_terminal_valuation_uses_final_close(env_class, final_close, expected_assets):
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    data = pd.DataFrame(
        {"date": dates, "tic": "AAA", "close": [100.0, 104.0, final_close]}
    )
    env = env_class(
        df=data,
        daily_information_cols=["close"],
        hmax=5000,
        initial_amount=10_000,
        buy_cost_pct=0,
        sell_cost_pct=0,
        random_start=False,
    )
    env.reset(seed=5)
    env.step(np.array([1.0]))
    env.step(np.array([0.0]))
    state, _, terminated, truncated, info = env.step(np.array([1.0]))

    assert terminated and not truncated
    np.testing.assert_array_equal(state, [5000, 50, final_close])
    assert info["environment/total_assets"] == expected_assets
    assert info["environment/GainLoss_pct"] == pytest.approx(
        (expected_assets / 10_000 - 1) * 100
    )
    assets = env.save_asset_memory()
    assert assets["date"].tolist() == dates
    assert assets["total_assets"].tolist() == [10_000, 10_200, expected_assets]
    assert env.save_action_memory()["date"].tolist() == dates[:-1]


@pytest.fixture(scope="session")
def ticker_list():
    return ["AAPL", "GOOG"]


@pytest.fixture(scope="session")
def indicator_list():
    return ["open", "close", "high", "low", "volume"]


@pytest.fixture(scope="session")
def data(ticker_list):
    from finrl.meta.preprocessor.yahoodownloader import YahooDownloader

    return YahooDownloader(
        start_date="2019-01-01", end_date="2019-02-01", ticker_list=ticker_list
    ).fetch_data()


def test_zero_step(data, ticker_list):
    # Prove that zero actions results in zero stock buys, and no price changes
    init_amt = 1e6
    env = StockTradingEnvCashpenalty(
        df=data, initial_amount=init_amt, cache_indicator_data=False
    )
    _ = env.reset()

    # step with all zeros
    for i in range(2):
        actions = np.zeros(len(ticker_list))
        next_state, _, _, _, _ = env.step(actions)
        cash = next_state[0]
        holdings = next_state[1 : 1 + len(ticker_list)]
        asset_value = env.account_information["asset_value"][-1]
        total_assets = env.account_information["total_assets"][-1]

        assert cash == init_amt
        assert init_amt == total_assets

        assert np.sum(holdings) == 0
        assert asset_value == 0

        assert env.current_step == i + 1


def test_patient(data, ticker_list):
    # Prove that we just not buying any new assets if running out of cash and the cycle is not ended
    aapl_first_close = data[data["tic"] == "AAPL"].head(1)["close"].values[0]
    init_amt = aapl_first_close
    hmax = aapl_first_close * 100
    env = StockTradingEnvCashpenalty(
        df=data,
        initial_amount=init_amt,
        hmax=hmax,
        cache_indicator_data=False,
        patient=True,
        random_start=False,
    )
    _ = env.reset()

    actions = np.array([1.0, 1.0])
    next_state, _, is_done, _, _ = env.step(actions)
    holdings = next_state[1 : 1 + len(ticker_list)]

    assert not is_done
    assert np.sum(holdings) == 0


@pytest.mark.xfail(reason="Not implemented")
def test_cost_penalties():
    raise NotImplementedError


@pytest.mark.xfail(reason="Not implemented")
def test_purchases():
    raise NotImplementedError


@pytest.mark.xfail(reason="Not implemented")
def test_gains():
    raise NotImplementedError


@pytest.mark.skip(reason="this test is not working correctly")
def test_validate_caching(data):
    # prove that results with or without caching don't change anything
    init_amt = 1e6
    env_uncached = StockTradingEnvCashpenalty(
        df=data, initial_amount=init_amt, cache_indicator_data=False
    )
    env_cached = StockTradingEnvCashpenalty(
        df=data, initial_amount=init_amt, cache_indicator_data=True
    )
    _ = env_uncached.reset()
    _ = env_cached.reset()
    for i in range(10):
        actions = np.random.uniform(low=-1, high=1, size=2)
        print(f"actions: {actions}")
        un_state, un_reward, _, _, _ = env_uncached.step(actions)
        ca_state, ca_reward, _, _, _ = env_cached.step(actions)

        assert un_state == ca_state
        assert un_reward == ca_reward
