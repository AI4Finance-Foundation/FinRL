from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_stoploss import (
    StockTradingEnvStopLoss,
)


def _make_single_stock_df(sell_price: float) -> pd.DataFrame:
    prices = [100.0, sell_price, sell_price, sell_price]
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "tic": ["AAA"] * 4,
            "open": prices,
            "close": prices,
            "high": prices,
            "low": prices,
            "volume": [1000] * 4,
        }
    )


@pytest.mark.parametrize(
    ("sell_price", "sell_shares", "expected_reward"),
    [
        # High profit: close=130, target=120 -> +10 per share sold.
        # total_assets=101500, initial_amount=100000, current_step=2.
        (130.0, 50, 0.010000),
        (130.0, 25, 0.008750),
        (130.0, 1, 0.007550),
        # Low profit: close=110, target=120 -> -10 per share sold.
        # total_assets=100500, initial_amount=100000, current_step=2.
        (110.0, 50, 0.000000),
        (110.0, 25, 0.001250),
        (110.0, 1, 0.002450),
    ],
)
def test_sell_profit_adjustment_scales_with_sold_shares(
    sell_price, sell_shares, expected_reward
):
    env = StockTradingEnvStopLoss(
        df=_make_single_stock_df(sell_price),
        initial_amount=100_000.0,
        hmax=10_000.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        stoploss_penalty=0.9,
        profit_loss_ratio=2.0,
        cash_penalty_proportion=0.1,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    env.step(np.array([0.5]))  # buy 50 shares at $100
    env.step(np.array([-sell_shares * sell_price / 10_000.0]))
    _, reward, done, _, _ = env.step(np.array([0.0]))

    assert not done
    assert reward == pytest.approx(expected_reward, abs=1e-6)


def test_sell_profit_adjustment_ignores_concurrent_buy_of_other_stock():
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "tic": ["AAA", "BBB"] * 4,
            "open": [100.0, 100.0, 130.0, 100.0, 130.0, 100.0, 130.0, 100.0],
            "close": [100.0, 100.0, 130.0, 100.0, 130.0, 100.0, 130.0, 100.0],
            "high": [100.0, 100.0, 130.0, 100.0, 130.0, 100.0, 130.0, 100.0],
            "low": [100.0, 100.0, 130.0, 100.0, 130.0, 100.0, 130.0, 100.0],
            "volume": [1000] * 8,
        }
    )
    env = StockTradingEnvStopLoss(
        df=df,
        initial_amount=100_000.0,
        hmax=10_000.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        stoploss_penalty=0.9,
        profit_loss_ratio=2.0,
        cash_penalty_proportion=0.1,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    env.step(np.array([0.5, 0.0]))  # buy 50 AAA at $100
    # Sell 20 AAA at $130 (+10/share -> +200 additional reward) and buy 20 BBB at $100.
    env.step(np.array([-20.0 * 130.0 / 10_000.0, 20.0 * 100.0 / 10_000.0]))
    state, reward, done, _, _ = env.step(np.array([0.0, 0.0]))

    assert not done
    np.testing.assert_allclose(state[1:3], [30.0, 20.0])
    # total_assets=101500, additional_reward=20 * 10 = 200 -> ((101700/100000)-1)/2
    assert reward == pytest.approx(0.008500, abs=1e-6)
