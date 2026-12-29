from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.meta.env_stock_trading.env_stocktrading_stoploss import (
    StockTradingEnvStopLoss,
)


def test_patient_rejected_buy_does_not_update_avg_buy_price():
    # Regression test for #1508: a purchase rejected for lack of cash
    # (patient=True) must not update n_buys / avg_buy_price.
    data = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "tic": ["AAA"] * 4,
            "open": [100.0, 150.0, 150.0, 150.0],
            "close": [100.0, 150.0, 150.0, 150.0],
            "high": [100.0, 150.0, 150.0, 150.0],
            "low": [100.0, 150.0, 150.0, 150.0],
            "volume": [100] * 4,
        }
    )
    env = StockTradingEnvStopLoss(
        df=data,
        initial_amount=100,
        hmax=100,
        buy_cost_pct=0,
        sell_cost_pct=0,
        cache_indicator_data=False,
        patient=True,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()

    # Buy 1 share at $100: action 1.0 * hmax 100 / close 100 = 1 share.
    env.step(np.array([1.0]))
    assert env.n_buys[0] == 1
    assert env.avg_buy_price[0] == 100.0

    # Attempt another buy at $150 with no cash left: rejected (patient).
    state, _, done, _, _ = env.step(np.array([1.0]))
    assert not done
    assert state[1] == 1  # holdings unchanged
    assert env.n_buys[0] == 1
    assert env.avg_buy_price[0] == 100.0
