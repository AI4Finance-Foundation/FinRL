from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


def _make_env(
    prices: list[list[float]],
    *,
    initial_amount: float = 10_000.0,
    buy_cost_pct: list[float] | None = None,
    initial: bool = True,
    previous_state: list[float] | None = None,
) -> StockTradingEnv:
    n_days = len(prices)
    n_stocks = len(prices[0])
    costs = [0.001] * n_stocks if buy_cost_pct is None else buy_cost_pct
    rows = [
        {
            "date": f"2020-01-{day + 1:02d}",
            "tic": f"S{stock}",
            "close": float(prices[day][stock]),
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
        initial_amount=initial_amount,
        num_stock_shares=[0] * n_stocks,
        buy_cost_pct=costs,
        sell_cost_pct=costs,
        reward_scaling=1.0,
        state_space=1 + 2 * n_stocks,
        action_space=n_stocks,
        tech_indicator_list=[],
        initial=initial,
        previous_state=[] if previous_state is None else previous_state,
        print_verbosity=100,
    )


def test_buy_with_negative_cash_does_not_short_or_credit_account():
    env = _make_env(
        [[20.0, 19.99], [20.0, 19.99]],
        initial=False,
        previous_state=[-100.0, 20.0, 19.99, 10, 5],
    )
    env.reset()

    state, _, _, _, _ = env.step(np.array([0.5, 0.0]))

    assert state[0] == pytest.approx(-100.0)
    assert state[3:5] == [10, 5]
    assert env.cost == pytest.approx(0.0)
    assert env.trades == 0


@pytest.mark.parametrize("shares", [3, 10])
def test_buy_exact_unit_cost_does_not_turn_cash_negative_and_short_next_stock(shares):
    exact_cash = shares * (19.99 * 1.001)
    env = _make_env(
        [[20.0, 19.99], [20.0, 19.99]],
        initial_amount=exact_cash,
        buy_cost_pct=[0.001, 0.001],
    )
    env.reset()

    # S1 has the larger action and runs first, spending all cash.
    # S0 (1 share) runs next and must not short a share on float rounding debt.
    state, _, _, _, _ = env.step(np.array([0.01, shares / 100]))

    assert state[0] == pytest.approx(0.0, abs=1e-12)
    assert state[3:5] == [0.0, shares]
    assert env.cost == pytest.approx(19.99 * shares * 0.001)
    assert env.trades == 1


def test_buy_with_negative_cash_and_zero_holdings_leaves_position_zero():
    env = _make_env(
        [[50.0], [50.0]],
        initial=False,
        previous_state=[-25.0, 50.0, 0],
    )
    env.reset()

    state, _, _, _, _ = env.step(np.array([0.2]))

    assert state[0] == pytest.approx(-25.0)
    assert state[2:3] == [0]
    assert env.cost == pytest.approx(0.0)
    assert env.trades == 0


def test_buy_below_unit_cost_does_not_overdraw_cash():
    unit_cost = 19.99 * 1.001
    cash = np.nextafter(10 * unit_cost, 0.0)
    env = _make_env([[19.99], [19.99]], initial_amount=cash, buy_cost_pct=[0.001])
    env.reset()

    state, _, _, _, _ = env.step(np.array([0.1]))

    assert state[2] == 9
    assert 0 < state[0] < unit_cost
    assert state[0] == pytest.approx(cash - 9 * unit_cost)
    assert env.trades == 1
