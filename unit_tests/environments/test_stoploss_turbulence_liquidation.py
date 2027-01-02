from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading_stoploss import (
    StockTradingEnvStopLoss,
)


def _make_single_asset_df(turbulence: list[float]) -> pd.DataFrame:
    dates = [f"2024-01-{i + 1:02d}" for i in range(len(turbulence))]
    return pd.DataFrame(
        {
            "date": dates,
            "tic": ["AAA"] * len(dates),
            "open": [100.0] * len(dates),
            "close": [100.0] * len(dates),
            "high": [100.0] * len(dates),
            "low": [100.0] * len(dates),
            "volume": [1000] * len(dates),
            "turbulence": turbulence,
        }
    )


@pytest.mark.parametrize(
    "buy_action, expected_shares",
    [
        (0.5, 10.0),
        (1.0, 20.0),
    ],
)
def test_turbulence_liquidates_full_discrete_lot_holdings(
    buy_action: float,
    expected_shares: float,
) -> None:
    df = _make_single_asset_df([0.0, 80.0, 0.0])
    env = StockTradingEnvStopLoss(
        df=df,
        initial_amount=10000.0,
        hmax=2000.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        discrete_actions=True,
        shares_increment=10,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    state_after_buy, _, _, _, _ = env.step(np.array([buy_action]))
    assert state_after_buy[1] == pytest.approx(expected_shares)

    state_after_turb, _, _, _, _ = env.step(np.array([0.0]))
    assert state_after_turb[0] == pytest.approx(10000.0)
    assert state_after_turb[1] == pytest.approx(0.0)
    assert env.transaction_memory[-1][0] == pytest.approx(-expected_shares)


def test_turbulence_liquidates_full_discrete_holdings_with_costs() -> None:
    df = _make_single_asset_df([0.0, 80.0, 0.0])
    env = StockTradingEnvStopLoss(
        df=df,
        initial_amount=10000.0,
        hmax=2000.0,
        buy_cost_pct=0.001,
        sell_cost_pct=0.001,
        discrete_actions=True,
        shares_increment=10,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    state_after_buy, _, _, _, _ = env.step(np.array([1.0]))
    assert state_after_buy[0] == pytest.approx(7998.0)
    assert state_after_buy[1] == pytest.approx(20.0)

    state_after_turb, _, _, _, _ = env.step(np.array([0.0]))
    assert state_after_turb[0] == pytest.approx(9996.0)
    assert state_after_turb[1] == pytest.approx(0.0)
    assert env.transaction_memory[-1][0] == pytest.approx(-20.0)


@pytest.mark.parametrize("discrete_actions", [True, False])
@pytest.mark.parametrize("cash", [13000.0, 50000.0])
def test_turbulence_skips_zero_price_assets_without_warning(
    discrete_actions: bool, cash: float
) -> None:
    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "tic": ["AAA", "BBB"] * 3,
            "open": [100.0, 100.0, 0.0, 100.0, 100.0, 100.0],
            "close": [100.0, 100.0, 0.0, 100.0, 100.0, 100.0],
            "high": [100.0, 100.0, 0.0, 100.0, 100.0, 100.0],
            "low": [100.0, 100.0, 0.0, 100.0, 100.0, 100.0],
            "volume": [1000] * 6,
            "turbulence": [0.0, 0.0, 80.0, 80.0, 0.0, 0.0],
        }
    )
    env = StockTradingEnvStopLoss(
        df=df,
        initial_amount=cash,
        hmax=2000.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        discrete_actions=discrete_actions,
        shares_increment=10,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    env.step(np.array([0.5, 1.0]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        state, _, _, _, _ = env.step(np.array([0.0, 0.0]))

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert state[0] == pytest.approx(cash - 1000.0)
    assert state[1] == pytest.approx(10.0)
    assert state[2] == pytest.approx(0.0)
    np.testing.assert_allclose(env.transaction_memory[-1], [0.0, -20.0])
