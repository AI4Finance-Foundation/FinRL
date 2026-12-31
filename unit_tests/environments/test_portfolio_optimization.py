from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def _flat_price_env(tmp_path, comission_fee_pct):
    data = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-06", periods=4).strftime("%Y-%m-%d"),
            "tic": ["AAA"] * 4,
            "close": [100.0] * 4,
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        time_window=1,
        comission_fee_model="wvm",
        comission_fee_pct=comission_fee_pct,
        cwd=str(tmp_path),
    )
    env.reset()
    return env


@pytest.mark.parametrize(
    ("comission_fee_pct", "stock_weight", "expected_value"),
    [
        # 25% of 10,000 bought: the fee is 0.1% of 2,500
        (0.001, 0.25, 9997.5),
        # no commission: nothing is deducted
        (0.0, 0.25, 10000.0),
        # 75% of 10,000 bought: the fee is 0.1% of 7,500
        (0.001, 0.75, 9992.5),
    ],
)
def test_wvm_fee_is_commission_rate_times_turnover(
    tmp_path, comission_fee_pct, stock_weight, expected_value
):
    env = _flat_price_env(tmp_path, comission_fee_pct)

    env.step([1 - stock_weight, stock_weight])

    assert env._portfolio_value == pytest.approx(expected_value)
    # the trade is made instead of falling back to the previous (all cash) weights
    assert env._final_weights[-1][1] == pytest.approx(
        stock_weight * 10000.0 / expected_value
    )


def _trf_env(tmp_path, closes_by_tic, comission_fee_pct):
    dates = pd.date_range("2025-01-06", periods=len(next(iter(closes_by_tic.values()))))
    data = pd.DataFrame(
        {
            "date": [
                date.strftime("%Y-%m-%d")
                for closes in closes_by_tic.values()
                for date in dates
            ],
            "tic": [tic for tic, closes in closes_by_tic.items() for _ in closes],
            "close": [price for closes in closes_by_tic.values() for price in closes],
        }
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        time_window=1,
        comission_fee_model="trf",
        comission_fee_pct=comission_fee_pct,
        cwd=str(tmp_path),
    )
    env.reset()
    return env


def test_trf_charges_commission_on_entry_and_full_exit(tmp_path):
    price = 100.0 * 1.0005
    env = _trf_env(tmp_path, {"AAA": [100.0, price, price, price]}, 0.001)

    # all cash -> all stock: mu = 1 - c, and the 0.1% fee outweighs the +0.05% move
    _, reward, *_ = env.step([0.0, 1.0])
    assert env._info["trf_mu"] == pytest.approx(0.999)
    assert env._portfolio_value == pytest.approx(10000.0 * 0.999 * 1.0005, rel=1e-5)
    assert reward < 0

    # all stock -> all cash at a flat price: 99.9% of the pre-sale value remains
    env.step([1.0, 0.0])
    assert env._info["trf_mu"] == pytest.approx(0.999)
    assert env._portfolio_value == pytest.approx(
        10000.0 * 0.999 * 1.0005 * 0.999, rel=1e-5
    )


@pytest.mark.parametrize(
    ("comission_fee_pct", "stock_weight", "stock_return"),
    [
        (0.001, 0.25, 0.0),
        (0.001, 0.75, 0.01),
        (0.001, 1.0, -0.01),
        # staying in cash makes no trade and pays no fee
        (0.001, 0.0, 0.02),
        # zero fee leaves the portfolio value untouched by the rebalance
        (0.0, 0.5, 0.01),
    ],
)
def test_trf_matches_closed_form_from_cash(
    tmp_path, comission_fee_pct, stock_weight, stock_return
):
    env = _trf_env(
        tmp_path,
        {"AAA": [100.0, 100.0 * (1 + stock_return), 100.0, 100.0]},
        comission_fee_pct,
    )

    env.step([1 - stock_weight, stock_weight])

    expected_mu = (1 - comission_fee_pct) / (1 - comission_fee_pct * (1 - stock_weight))
    expected_value = 10000.0 * expected_mu * (1 + stock_weight * stock_return)
    assert env._info["trf_mu"] == pytest.approx(expected_mu)
    assert env._portfolio_value == pytest.approx(expected_value, rel=1e-5)


def test_trf_hold_and_stock_to_stock_switch(tmp_path):
    closes = {"AAA": [100.0] * 5, "BBB": [50.0] * 5}
    env = _trf_env(tmp_path, closes, 0.001)

    env.step([0.5, 0.5, 0.0])
    assert env._info["trf_mu"] == pytest.approx((1 - 0.001) / (1 - 0.001 * 0.5))

    # holding the same weights at flat prices pays no commission
    env.step([0.5, 0.5, 0.0])
    assert env._info["trf_mu"] == pytest.approx(1.0)

    # investing the remaining cash into AAA charges 0.1% on that half of the book
    env.step([0.0, 1.0, 0.0])
    assert env._info["trf_mu"] == pytest.approx(1 - 0.001 * 0.5)

    # switching fully from AAA to BBB keeps zero cash before and after: mu = (1 - c)^2
    env.step([0.0, 0.0, 1.0])
    assert env._info["trf_mu"] == pytest.approx((1 - 0.001) ** 2)


@pytest.mark.parametrize("tics_in_portfolio", [["BBB", "CCC"], ["CCC", "BBB"]])
def test_enumerate_portfolio_names_the_weights(tmp_path, capsys, tics_in_portfolio):
    closes = {"AAA": [100.0, 100.0], "BBB": [100.0, 110.0], "CCC": [100.0, 120.0]}
    data = pd.DataFrame(
        [
            {"date": date, "tic": tic, "close": close}
            for tic, prices in closes.items()
            for date, close in zip(["2025-01-06", "2025-01-07"], prices)
        ]
    )
    env = PortfolioOptimizationEnv(
        df=data,
        initial_amount=10000.0,
        features=["close"],
        tics_in_portfolio=tics_in_portfolio,
        cwd=str(tmp_path),
    )
    env.reset()
    capsys.readouterr()

    env.enumerate_portfolio()
    assert capsys.readouterr().out.splitlines() == [
        "Index: 0. Tic: Cash",
        "Index: 1. Tic: BBB",
        "Index: 2. Tic: CCC",
    ]
    # All the money at index 2 earns the return of CCC.
    env.step([0, 0, 1])
    assert env._portfolio_value == pytest.approx(12000.0)
