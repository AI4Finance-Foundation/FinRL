from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_cashpenalty import (
    StockTradingEnvCashpenalty,
)
from finrl.meta.env_stock_trading.env_stocktrading_stoploss import (
    StockTradingEnvStopLoss,
)


def _make_two_stock_df():
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    return pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "tic": ["AAA", "BBB"] * 3,
            "open": [100.0] * 6,
            "close": [100.0] * 6,
            "high": [100.0] * 6,
            "low": [100.0] * 6,
            "volume": [1000] * 6,
        }
    )


@pytest.mark.parametrize(
    "env_cls", [StockTradingEnvCashpenalty, StockTradingEnvStopLoss]
)
@pytest.mark.parametrize(
    ("sell_cost_pct", "expected_cash"),
    [
        (0.01, 990.0),
        (0.0, 1000.0),
    ],
)
def test_patient_cash_shortage_preserves_sell_cost(
    env_cls, sell_cost_pct, expected_cash
):
    df = _make_two_stock_df()
    env = env_cls(
        df=df,
        initial_amount=1010.0,
        hmax=2000.0,
        buy_cost_pct=0.01,
        sell_cost_pct=sell_cost_pct,
        patient=True,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()

    # Buy 10 shares of AAA at $100 ($1000 spend + $10 buy cost -> $0 cash).
    state, _, done, _, _ = env.step(np.array([0.5, 0.0]))
    assert not done
    assert state[0] == pytest.approx(0.0)
    np.testing.assert_allclose(state[1:3], [10.0, 0.0])

    # Sell 10 AAA ($1000 proceeds) and try to buy 10 BBB ($1000 + $10 fee).
    # Patient mode rejects buying BBB while still executing the AAA sale.
    state, _, done, _, _ = env.step(np.array([-0.5, 0.5]))
    assert not done
    np.testing.assert_allclose(state[1:3], [0.0, 0.0])
    assert state[0] == pytest.approx(expected_cash)
    assert env.transaction_memory[-1][0] == pytest.approx(-10.0)
    assert env.transaction_memory[-1][1] == pytest.approx(0.0)
