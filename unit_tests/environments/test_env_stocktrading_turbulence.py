from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


def _make_env(
    prices: np.ndarray,
    turbulence: np.ndarray,
    *,
    num_stock_shares: list[int] | None = None,
    cost: float = 0.001,
    risk_indicator_col: str = "turbulence",
    threshold: float = 70.0,
    initial: bool = True,
    previous_state: list[float] | None = None,
) -> StockTradingEnv:
    n_days, n_stocks = prices.shape
    if num_stock_shares is None:
        num_stock_shares = [0] * n_stocks
    rows = [
        {
            "date": f"2020-03-{day + 1:02d}",
            "tic": f"S{stock}",
            "close": float(prices[day, stock]),
            risk_indicator_col: float(turbulence[day]),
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
        num_stock_shares=num_stock_shares,
        buy_cost_pct=[cost] * n_stocks,
        sell_cost_pct=[cost] * n_stocks,
        reward_scaling=1.0,
        state_space=1 + 2 * n_stocks,
        action_space=n_stocks,
        tech_indicator_list=[],
        turbulence_threshold=threshold,
        risk_indicator_col=risk_indicator_col,
        initial=initial,
        previous_state=[] if previous_state is None else previous_state,
    )


def test_day0_turbulence_blocks_buys_and_liquidates_multi_stock():
    prices = np.array([[50.0, 20.0], [40.0, 16.0], [42.0, 17.0], [44.0, 18.0]])
    env = _make_env(
        prices,
        np.array([85.0, 20.0, 20.0, 20.0]),
        num_stock_shares=[10, 0],
        risk_indicator_col="vix",
        threshold=70.0,
    )

    env.reset()
    assert env.turbulence == pytest.approx(85.0)

    # Day 0 breaches threshold: liquidate 10 shares of S0 and block both buys.
    state, _, _, _, _ = env.step(np.array([0.5, 0.5]))
    assert state[0] == pytest.approx(10_000.0 + 10.0 * 50.0 * 0.999)
    assert state[3:5] == [0, 0]
    assert env.turbulence == pytest.approx(20.0)

    # Day 1 is below threshold: buying resumes normally.
    state, _, _, _, _ = env.step(np.array([0.1, 0.5]))
    assert state[3:5] == [10, 50]
    expected_cash = 10_000.0 + 10.0 * 50.0 * 0.999 - (10.0 * 40.0 + 50.0 * 16.0) * 1.001
    assert state[0] == pytest.approx(expected_cash)


def test_day0_turbulence_single_stock_and_after_reset():
    prices = np.array([[50.0], [40.0], [42.0]])
    env = _make_env(
        prices,
        np.array([90.0, 20.0, 20.0]),
        num_stock_shares=[10],
        threshold=70.0,
    )

    env.reset()
    assert env.turbulence == pytest.approx(90.0)
    state, _, _, _, _ = env.step(np.array([0.5]))
    assert state[0] == pytest.approx(10_000.0 + 10.0 * 50.0 * 0.999)
    assert state[2:3] == [0]

    # Second episode reset must also read day-0 turbulence.
    env.reset()
    assert env.turbulence == pytest.approx(90.0)
    state, _, _, _, _ = env.step(np.array([0.5]))
    assert state[0] == pytest.approx(10_000.0 + 10.0 * 50.0 * 0.999)
    assert state[2:3] == [0]


def test_day0_turbulence_liquidates_resumed_previous_state():
    prices = np.array([[50.0, 20.0], [40.0, 16.0], [42.0, 17.0]])
    env = _make_env(
        prices,
        np.array([80.0, 80.0, 20.0]),
        initial=False,
        previous_state=[5000.0, 50.0, 20.0, 20, 0],
        cost=0.0,
        threshold=70.0,
    )

    env.reset()
    assert env.turbulence == pytest.approx(80.0)
    state, _, _, _, _ = env.step(np.array([0.2, 0.2]))
    assert state[0] == pytest.approx(6000.0)
    assert state[3:5] == [0, 0]


def test_day0_below_threshold_allows_normal_trading():
    prices = np.array([[50.0, 20.0], [51.0, 21.0], [52.0, 22.0]])
    env = _make_env(
        prices,
        np.array([15.0, 15.0, 15.0]),
        threshold=70.0,
    )

    env.reset()
    assert env.turbulence == pytest.approx(15.0)
    state, _, _, _, _ = env.step(np.array([0.2, 0.5]))
    assert state[3:5] == [20, 50]
    assert state[0] == pytest.approx(10_000.0 - (20.0 * 50.0 + 50.0 * 20.0) * 1.001)
