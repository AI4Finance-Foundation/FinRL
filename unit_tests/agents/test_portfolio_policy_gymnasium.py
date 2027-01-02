from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest
import torch

from finrl.agents.portfolio_optimization.algorithms import PolicyGradient
from finrl.agents.portfolio_optimization.architectures import EIIE
from finrl.agents.portfolio_optimization.models import DRLAgent
from finrl.meta.env_portfolio_optimization.env_portfolio_optimization import (
    PortfolioOptimizationEnv,
)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _sample_df():
    dates = pd.date_range("2025-01-06", periods=8).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "date": list(dates) * 2,
            "tic": ["AAA"] * 8 + ["BBB"] * 8,
            "close": [
                100.0,
                102.0,
                105.0,
                103.0,
                108.0,
                111.0,
                115.0,
                120.0,
                50.0,
                52.0,
                51.0,
                55.0,
                58.0,
                60.0,
                62.0,
                66.0,
            ],
            "high": [
                101.0,
                103.0,
                106.0,
                104.0,
                109.0,
                112.0,
                116.0,
                121.0,
                51.0,
                53.0,
                52.0,
                56.0,
                59.0,
                61.0,
                63.0,
                67.0,
            ],
            "low": [
                99.0,
                101.0,
                104.0,
                102.0,
                107.0,
                110.0,
                114.0,
                119.0,
                49.0,
                51.0,
                50.0,
                54.0,
                57.0,
                59.0,
                61.0,
                65.0,
            ],
        }
    )


def _make_env(tmp_path, new_gym_api):
    return PortfolioOptimizationEnv(
        df=_sample_df(),
        initial_amount=1000.0,
        features=["close", "high", "low"],
        time_window=3,
        comission_fee_pct=0.001,
        cwd=str(tmp_path),
        new_gym_api=new_gym_api,
    )


def _policy_kwargs():
    return {
        "initial_features": 3,
        "k_size": 2,
        "conv_mid_features": 2,
        "conv_final_features": 4,
        "time_window": 3,
    }


def test_train_matches_legacy_api_when_new_gym_api_is_true(tmp_path):
    torch.manual_seed(0)
    legacy_env = _make_env(tmp_path, new_gym_api=False)
    legacy_agent = DRLAgent(legacy_env).get_model(
        "pg",
        model_kwargs={"policy": EIIE, "batch_size": 2, "lr": 1e-2},
        policy_kwargs=_policy_kwargs(),
    )
    DRLAgent.train_model(legacy_agent, episodes=2)

    torch.manual_seed(0)
    gym_env = _make_env(tmp_path, new_gym_api=True)
    gym_agent = DRLAgent(gym_env).get_model(
        "pg",
        model_kwargs={"policy": EIIE, "batch_size": 2, "lr": 1e-2},
        policy_kwargs=_policy_kwargs(),
    )
    DRLAgent.train_model(gym_agent, episodes=2)

    assert gym_env._portfolio_value == pytest.approx(
        legacy_env._portfolio_value, rel=1e-6
    )
    assert gym_env._reward == pytest.approx(legacy_env._reward, rel=1e-6)
    np.testing.assert_allclose(
        gym_env._final_weights[-1], legacy_env._final_weights[-1], rtol=1e-6
    )
    assert len(gym_agent.train_buffer) == 0
    for legacy_p, gym_p in zip(
        legacy_agent.train_policy.parameters(), gym_agent.train_policy.parameters()
    ):
        assert torch.allclose(legacy_p, gym_p)


@pytest.mark.parametrize("train_new_api", [False, True])
def test_train_validation_env_supports_new_gym_api(tmp_path, train_new_api):
    torch.manual_seed(0)
    train_env = _make_env(tmp_path, new_gym_api=train_new_api)
    val_env = _make_env(tmp_path, new_gym_api=True)
    agent = PolicyGradient(
        train_env,
        policy=EIIE,
        policy_kwargs=_policy_kwargs(),
        validation_env=val_env,
        batch_size=2,
        lr=1e-2,
    )

    agent.train(episodes=1)

    assert len(agent.train_buffer) == 0
    assert len(val_env._asset_memory["final"]) == val_env.episode_length + 1
    assert val_env._portfolio_value > 1000.0


def test_drl_validation_supports_new_gym_api_with_online_learning(tmp_path):
    torch.manual_seed(0)
    legacy_train_env = _make_env(tmp_path, new_gym_api=False)
    legacy_test_env = _make_env(tmp_path, new_gym_api=False)
    legacy_model = DRLAgent(legacy_train_env).get_model(
        "pg",
        model_kwargs={"policy": EIIE, "batch_size": 2, "lr": 1e-2},
        policy_kwargs=_policy_kwargs(),
    )
    DRLAgent.train_model(legacy_model, episodes=1)
    DRLAgent.DRL_validation(
        legacy_model, legacy_test_env, online_training_period=2, learning_rate=1e-2
    )

    torch.manual_seed(0)
    train_env = _make_env(tmp_path, new_gym_api=False)
    test_env = _make_env(tmp_path, new_gym_api=True)
    model = DRLAgent(train_env).get_model(
        "pg",
        model_kwargs={"policy": EIIE, "batch_size": 2, "lr": 1e-2},
        policy_kwargs=_policy_kwargs(),
    )
    DRLAgent.train_model(model, episodes=1)
    DRLAgent.DRL_validation(
        model, test_env, online_training_period=2, learning_rate=1e-2
    )

    assert len(test_env._asset_memory["final"]) == test_env.episode_length + 1
    assert test_env._portfolio_value == pytest.approx(
        legacy_test_env._portfolio_value, rel=1e-6
    )
    assert test_env._reward == pytest.approx(legacy_test_env._reward, rel=1e-6)
    for legacy_p, gym_p in zip(
        legacy_model.test_policy.parameters(), model.test_policy.parameters()
    ):
        assert torch.allclose(legacy_p, gym_p)
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            model.train_policy.parameters(), model.test_policy.parameters()
        )
    )


def test_train_stops_on_truncated_five_tuple_step():
    class _TruncatingGymEnv:
        episode_length = 3
        portfolio_size = 2

        def __init__(self):
            self.steps = 0

        def reset(self):
            self.steps = 0
            return np.ones((3, 2, 3), dtype=np.float32), {"step": 0}

        def step(self, action):
            self.steps += 1
            obs = np.full((3, 2, 3), float(self.steps), dtype=np.float32)
            info = {
                "price_variation": np.array([1.0, 1.02, 0.99], dtype=np.float32),
                "trf_mu": 1.0,
            }
            return obs, 0.01, False, self.steps >= self.episode_length, info

    torch.manual_seed(0)
    env = _TruncatingGymEnv()
    agent = PolicyGradient(
        env,
        policy=EIIE,
        policy_kwargs={
            "initial_features": 3,
            "k_size": 2,
            "conv_mid_features": 2,
            "conv_final_features": 4,
            "time_window": 3,
        },
        batch_size=2,
        lr=1e-2,
    )

    agent.train(episodes=1)

    assert env.steps == 3
    assert len(agent.train_buffer) == 0
