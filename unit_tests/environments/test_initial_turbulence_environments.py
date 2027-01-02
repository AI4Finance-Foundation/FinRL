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


def _make_df(turbulence: list[float] | None) -> pd.DataFrame:
    n_days = len(turbulence) if turbulence is not None else 3
    dates = [f"2024-01-{i + 1:02d}" for i in range(n_days)]
    data: dict[str, list] = {
        "date": dates,
        "tic": ["AAA"] * n_days,
        "open": [100.0] * n_days,
        "close": [100.0] * n_days,
        "high": [100.0] * n_days,
        "low": [100.0] * n_days,
        "volume": [1000] * n_days,
    }
    if turbulence is not None:
        data["turbulence"] = turbulence
    return pd.DataFrame(data)


@pytest.mark.parametrize(
    "env_cls", [StockTradingEnvStopLoss, StockTradingEnvCashpenalty]
)
@pytest.mark.parametrize("cache_indicator_data", [False, True])
def test_initial_day_turbulence_breach_blocks_day0_buys_and_recovers(
    env_cls,
    cache_indicator_data: bool,
) -> None:
    df = _make_df([80.0, 10.0, 10.0])
    env = env_cls(
        df=df,
        initial_amount=1000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        turbulence_threshold=50.0,
        cache_indicator_data=cache_indicator_data,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    assert env.turbulence == pytest.approx(80.0)

    state_day0, _, _, _, _ = env.step(np.array([1.0]))
    assert state_day0[0] == pytest.approx(1000.0)
    assert state_day0[1] == pytest.approx(0.0)
    assert env.turbulence == pytest.approx(10.0)

    state_day1, _, _, _, _ = env.step(np.array([1.0]))
    assert state_day1[0] == pytest.approx(500.0)
    assert state_day1[1] == pytest.approx(5.0)


@pytest.mark.parametrize(
    "env_cls", [StockTradingEnvStopLoss, StockTradingEnvCashpenalty]
)
def test_random_start_reads_opening_day_turbulence(env_cls) -> None:
    df = _make_df([10.0, 90.0, 10.0, 10.0, 10.0, 10.0])
    env = env_cls(
        df=df,
        initial_amount=1000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=True,
        print_verbosity=100,
    )
    env.reset(seed=0)
    assert env.starting_point == 1
    assert env.turbulence == pytest.approx(90.0)

    state_open, _, _, _, _ = env.step(np.array([1.0]))
    assert state_open[0] == pytest.approx(1000.0)
    assert state_open[1] == pytest.approx(0.0)
    assert env.turbulence == pytest.approx(10.0)


@pytest.mark.parametrize(
    "env_cls", [StockTradingEnvStopLoss, StockTradingEnvCashpenalty]
)
def test_initial_day_turbulence_below_threshold_allows_day0_buy(env_cls) -> None:
    df = _make_df([10.0, 10.0, 10.0])
    env = env_cls(
        df=df,
        initial_amount=1000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        turbulence_threshold=50.0,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    assert env.turbulence == pytest.approx(10.0)

    state_day0, _, _, _, _ = env.step(np.array([1.0]))
    assert state_day0[0] == pytest.approx(500.0)
    assert state_day0[1] == pytest.approx(5.0)


@pytest.mark.parametrize(
    "env_cls", [StockTradingEnvStopLoss, StockTradingEnvCashpenalty]
)
def test_without_turbulence_threshold_does_not_require_turbulence_column(
    env_cls,
) -> None:
    df = _make_df(None)
    env = env_cls(
        df=df,
        initial_amount=1000.0,
        hmax=500.0,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        turbulence_threshold=None,
        cache_indicator_data=False,
        random_start=False,
        print_verbosity=100,
    )
    env.reset()
    assert env.turbulence == 0

    state_day0, _, _, _, _ = env.step(np.array([1.0]))
    assert state_day0[0] == pytest.approx(500.0)
    assert state_day0[1] == pytest.approx(5.0)
