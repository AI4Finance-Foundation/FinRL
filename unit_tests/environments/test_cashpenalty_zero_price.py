from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_cashpenalty import (
    StockTradingEnvCashpenalty,
)


def _make_two_asset_df(turb_day1: float = 0.0) -> pd.DataFrame:
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    return pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "tic": ["AAA", "BBB"] * 3,
            "open": [100.0, 100.0, 100.0, 0.0, 100.0, 100.0],
            "close": [100.0, 100.0, 100.0, 0.0, 100.0, 100.0],
            "high": [100.0, 100.0, 100.0, 0.0, 100.0, 100.0],
            "low": [100.0, 100.0, 100.0, 0.0, 100.0, 100.0],
            "volume": [1000] * 6,
            "turbulence": [0.0, 0.0, turb_day1, turb_day1, 0.0, 0.0],
        }
    )


@pytest.mark.parametrize("discrete_actions", [False, True])
def test_zero_closing_price_preserves_holdings_without_error_or_warning(
    discrete_actions: bool,
) -> None:
    env = StockTradingEnvCashpenalty(
        df=_make_two_asset_df(turb_day1=0.0),
        initial_amount=10000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        discrete_actions=discrete_actions,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    env.step(np.array([1.0, 0.6]))  # buy 5 AAA ($500) and 3 BBB ($300)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state_day1, reward_day1, done, _, _ = env.step(np.array([0.0, 1.0]))

    assert not done
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert np.isfinite(reward_day1)
    assert state_day1[0] == pytest.approx(9200.0)
    assert state_day1[1] == pytest.approx(5.0)
    assert state_day1[2] == pytest.approx(3.0)
    np.testing.assert_allclose(env.transaction_memory[-1], [0.0, 0.0])

    state_day2, _, _, _, _ = env.step(np.array([0.0, 0.0]))
    assert state_day2[0] == pytest.approx(9200.0)
    assert state_day2[1] == pytest.approx(5.0)
    assert state_day2[2] == pytest.approx(3.0)
    assert float(np.dot(env.holdings, env.closings)) == pytest.approx(800.0)


@pytest.mark.parametrize("discrete_actions", [False, True])
def test_turbulence_liquidation_skips_zero_price_assets(
    discrete_actions: bool,
) -> None:
    env = StockTradingEnvCashpenalty(
        df=_make_two_asset_df(turb_day1=80.0),
        initial_amount=10000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        discrete_actions=discrete_actions,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    env.step(np.array([1.0, 0.6]))  # buy 5 AAA ($500) and 3 BBB ($300)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state_day1, _, _, _, _ = env.step(np.array([0.0, 0.0]))

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert state_day1[0] == pytest.approx(9700.0)
    assert state_day1[1] == pytest.approx(0.0)
    assert state_day1[2] == pytest.approx(3.0)
    np.testing.assert_allclose(env.transaction_memory[-1], [-5.0, 0.0])
