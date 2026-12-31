from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.env_portfolio_allocation.env_portfolio import StockPortfolioEnv


def _make_portfolio_df():
    return pd.DataFrame(
        [
            {
                "date": f"2024-01-{day + 1:02d}",
                "tic": f"STOCK{stock}",
                "close": 100.0 + 5.0 * day + 2.0 * stock,
                "cov_list": np.eye(2),
                "indicator": 0.0,
            }
            for day in range(3)
            for stock in range(2)
        ],
        index=np.repeat(np.arange(3), 2),
    )


@pytest.mark.parametrize("precreate_results", [False, True])
def test_terminal_step_creates_results_dir_and_saves_plots(
    tmp_path, monkeypatch, precreate_results
):
    monkeypatch.chdir(tmp_path)
    results_dir = tmp_path / "results"
    if precreate_results:
        results_dir.mkdir()

    env = StockPortfolioEnv(
        df=_make_portfolio_df(),
        stock_dim=2,
        hmax=100,
        initial_amount=10_000.0,
        transaction_cost_pct=0.0,
        reward_scaling=1.0,
        state_space=2,
        action_space=2,
        tech_indicator_list=["indicator"],
    )
    env.reset()

    # Equal weights [0.5, 0.5]:
    # day 0 -> 1: close [100, 102] -> [105, 107], returns [5/100, 5/102]
    # day 1 -> 2: close [105, 107] -> [110, 112], returns [5/105, 5/107]
    expected_value = (
        10_000.0 * (1 + (5 / 100 + 5 / 102) / 2) * (1 + (5 / 105 + 5 / 107) / 2)
    )

    _, _, terminated, _, _ = env.step(np.array([0.0, 0.0]))
    assert not terminated
    _, _, terminated, _, _ = env.step(np.array([0.0, 0.0]))
    assert not terminated
    _, reward, terminated, truncated, _ = env.step(np.array([0.0, 0.0]))

    assert terminated
    assert not truncated
    assert reward == pytest.approx(expected_value, rel=1e-6)
    assert env.portfolio_value == pytest.approx(expected_value, rel=1e-6)

    for filename in ("cumulative_reward.png", "rewards.png"):
        plot_file = results_dir / filename
        assert plot_file.is_file()
        assert plot_file.read_bytes().startswith(b"\x89PNG")
