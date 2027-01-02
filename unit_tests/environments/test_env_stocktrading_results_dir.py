from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


def _make_env(
    *,
    make_plots: bool = False,
    model_name: str = "",
    mode: str = "",
    iteration: str = "1",
) -> StockTradingEnv:
    prices = np.array([[50.0, 20.0], [51.0, 21.0], [52.0, 19.0]])
    rows = [
        {
            "date": f"2020-01-{day + 1:02d}",
            "tic": f"S{stock}",
            "close": float(prices[day, stock]),
        }
        for day in range(prices.shape[0])
        for stock in range(prices.shape[1])
    ]
    df = pd.DataFrame(rows)
    df.index = df["date"].factorize()[0]
    return StockTradingEnv(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=10_000,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001, 0.001],
        sell_cost_pct=[0.001, 0.001],
        reward_scaling=1.0,
        state_space=5,
        action_space=2,
        tech_indicator_list=[],
        make_plots=make_plots,
        model_name=model_name,
        mode=mode,
        iteration=iteration,
        print_verbosity=100,
    )


@pytest.mark.parametrize("precreate_results", [False, True])
def test_terminal_step_make_plots_creates_results_dir(
    tmp_path, monkeypatch, precreate_results
):
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "results"
    if precreate_results:
        results_dir.mkdir()

    env = _make_env(make_plots=True)
    env.reset()
    env.step(np.array([0.2, 0.5]))
    env.step(np.array([0.0, 0.0]))
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0]))

    assert terminated
    assert not truncated
    plot_file = results_dir / "account_value_trade_1.png"
    assert plot_file.is_file()
    assert plot_file.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("make_plots", [False, True])
def test_terminal_step_model_name_and_mode_writes_csvs_and_plots(
    tmp_path, monkeypatch, make_plots
):
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "results"

    env = _make_env(
        make_plots=make_plots,
        model_name="dummy",
        mode="test",
        iteration="1",
    )
    env.reset()
    env.step(np.array([0.2, 0.5]))
    env.step(np.array([0.0, 0.0]))
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0]))

    assert terminated
    assert not truncated

    actions_csv = results_dir / "actions_test_dummy_1.csv"
    values_csv = results_dir / "account_value_test_dummy_1.csv"
    rewards_csv = results_dir / "account_rewards_test_dummy_1.csv"
    plot_png = results_dir / "account_value_test_dummy_1.png"

    df_actions = pd.read_csv(actions_csv)
    assert list(df_actions.columns) == ["date", "S0", "S1"]
    assert df_actions["S0"].tolist() == [20, 0]
    assert df_actions["S1"].tolist() == [50, 0]

    df_values = pd.read_csv(values_csv)
    assert list(df_values.columns) == ["account_value", "date", "daily_return"]
    assert df_values["date"].tolist() == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert df_values["account_value"].iloc[-1] == pytest.approx(env.asset_memory[-1])

    df_rewards = pd.read_csv(rewards_csv)
    assert list(df_rewards.columns) == ["account_rewards", "date"]
    assert df_rewards["date"].tolist() == ["2020-01-01", "2020-01-02"]
    assert df_rewards["account_rewards"].tolist() == pytest.approx(env.rewards_memory)

    assert plot_png.is_file()
    assert plot_png.read_bytes().startswith(b"\x89PNG")
    if make_plots:
        trade_plot = results_dir / "account_value_trade_1.png"
        assert trade_plot.is_file()
        assert trade_plot.read_bytes().startswith(b"\x89PNG")


def test_terminal_step_without_output_options_does_not_create_results_dir(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "results"

    env = _make_env(make_plots=False, model_name="", mode="")
    env.reset()
    env.step(np.array([0.2, 0.5]))
    env.step(np.array([0.0, 0.0]))
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0]))

    assert terminated
    assert not truncated
    assert not results_dir.exists()
