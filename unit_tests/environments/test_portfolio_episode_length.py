from __future__ import annotations

import pandas as pd
import pytest
import torch

from finrl.agents.portfolio_optimization.architectures import EIIE
from finrl.agents.portfolio_optimization.models import DRLAgent
from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)


def _sample_df(num_days):
    dates = pd.date_range("2025-01-06", periods=num_days).strftime("%Y-%m-%d")
    prices = [100.0 + 2.0 * i for i in range(num_days)]
    return pd.DataFrame(
        {
            "date": dates,
            "tic": ["AAA"] * num_days,
            "close": prices,
            "high": [p + 1.0 for p in prices],
            "low": [p - 1.0 for p in prices],
        }
    )


@pytest.mark.parametrize(
    ("num_days", "time_window", "expected_length"),
    [
        (6, 2, 4),
        (2, 1, 1),
        (4, 4, 0),
    ],
)
def test_episode_length_matches_trading_transitions(
    tmp_path, num_days, time_window, expected_length
):
    env = PortfolioOptimizationEnv(
        df=_sample_df(num_days),
        initial_amount=10000.0,
        features=["close"],
        time_window=time_window,
        cwd=str(tmp_path),
    )
    assert env.episode_length == expected_length


@pytest.mark.parametrize("new_gym_api", [False, True])
def test_terminal_fires_on_last_trading_step_and_writes_plots(tmp_path, new_gym_api):
    env = PortfolioOptimizationEnv(
        df=_sample_df(6),
        initial_amount=10000.0,
        features=["close", "high", "low"],
        time_window=2,
        cwd=str(tmp_path),
        new_gym_api=new_gym_api,
    )
    if new_gym_api:
        _, _ = env.reset()
    else:
        _ = env.reset()

    done_flags = []
    done = False
    while not done:
        step_out = env.step([0.2, 0.8])
        done = step_out[2]
        done_flags.append(done)

    assert done_flags == [False, False, False, True]
    assert len(env._asset_memory["final"]) == 5
    expected_value = (
        10000.0
        * (0.2 + 0.8 * 104 / 102)
        * (0.2 + 0.8 * 106 / 104)
        * (0.2 + 0.8 * 108 / 106)
        * (0.2 + 0.8 * 110 / 108)
    )
    assert env._portfolio_value == pytest.approx(expected_value, rel=1e-5)
    for plot_name in (
        "portfolio_value.png",
        "reward.png",
        "actions.png",
        "portfolio_summary.png",
    ):
        assert (tmp_path / "results" / "rl" / plot_name).is_file()


def test_policy_gradient_does_not_train_on_phantom_terminal_step(tmp_path):
    torch.manual_seed(0)
    env = PortfolioOptimizationEnv(
        df=_sample_df(6),
        initial_amount=10000.0,
        features=["close", "high", "low"],
        time_window=2,
        cwd=str(tmp_path),
    )
    agent = DRLAgent(env).get_model(
        "pg",
        model_kwargs={"batch_size": 2, "lr": 1e-2, "policy": EIIE},
        policy_kwargs={
            "initial_features": 3,
            "k_size": 2,
            "conv_mid_features": 2,
            "conv_final_features": 4,
            "time_window": 2,
        },
    )

    train_batches = []
    test_batches = []
    orig_ga = agent._gradient_ascent

    def record_ga(test=False):
        buf = agent.test_buffer if test else agent.train_buffer
        target = test_batches if test else train_batches
        target.append(len(buf))
        return orig_ga(test=test)

    agent._gradient_ascent = record_ga

    agent.train(episodes=1)
    assert train_batches == [2, 2]
    assert len(agent.train_buffer) == 0

    agent.test(env, online_training_period=1)
    assert test_batches == [1, 1, 1, 1]
    assert len(agent.test_buffer) == 0
