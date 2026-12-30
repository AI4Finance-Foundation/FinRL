from __future__ import annotations

import numpy as np
import pytest

from finrl.agents.portfolio_optimization.algorithms import PolicyGradient
from finrl.agents.portfolio_optimization.architectures import EI3, EIIE
from finrl.agents.portfolio_optimization.models import DRLAgent


class _DummyPortfolioEnv:
    def __init__(self, episode_length=4, portfolio_size=2, features=3, time_window=4):
        self.episode_length = episode_length
        self.portfolio_size = portfolio_size
        self.features = features
        self.time_window = time_window
        self._step = 0

    def reset(self):
        self._step = 0
        return self._observation()

    def step(self, action):
        self._step += 1
        done = self._step >= self.episode_length
        info = {
            "price_variation": np.array(
                [1.0] + [1.02] * self.portfolio_size, dtype=np.float32
            ),
            "trf_mu": 0.999,
        }
        return self._observation(), 0.0, done, info

    def _observation(self):
        return np.ones(
            (self.features, self.portfolio_size, self.time_window), dtype=np.float32
        )


def _eiie_kwargs(time_window=4):
    return {
        "initial_features": 3,
        "k_size": 2,
        "conv_mid_features": 2,
        "conv_final_features": 4,
        "time_window": time_window,
    }


def _ei3_kwargs(time_window=4):
    return {
        "initial_features": 3,
        "k_short": 2,
        "k_medium": 3,
        "conv_mid_features": 2,
        "conv_final_features": 4,
        "time_window": time_window,
    }


def test_get_model_does_not_mutate_caller_kwargs():
    env = _DummyPortfolioEnv(time_window=4)
    model_kwargs = {"batch_size": 2, "lr": 1e-2}
    policy_kwargs = _eiie_kwargs(time_window=4)

    model = DRLAgent(env).get_model(
        "pg",
        device="cpu",
        model_kwargs=model_kwargs,
        policy_kwargs=policy_kwargs,
    )

    assert isinstance(model, PolicyGradient)
    assert model_kwargs == {"batch_size": 2, "lr": 1e-2}
    assert policy_kwargs == _eiie_kwargs(time_window=4)
    assert model.device == "cpu"
    assert model.policy_kwargs == {**_eiie_kwargs(time_window=4), "device": "cpu"}

    # Reusing the shared model_kwargs directly with another architecture must
    # not leak EIIE's policy_kwargs (such as k_size) into EI3.
    second_model = PolicyGradient(
        env, policy=EI3, policy_kwargs=_ei3_kwargs(time_window=4), **model_kwargs
    )
    assert isinstance(second_model.train_policy, EI3)


def test_get_model_preserves_nested_policy_kwargs_when_argument_omitted():
    env = _DummyPortfolioEnv(time_window=4)
    nested_policy_kwargs = _eiie_kwargs(time_window=4)
    model_kwargs = {
        "policy": EIIE,
        "batch_size": 2,
        "lr": 1e-2,
        "policy_kwargs": nested_policy_kwargs,
    }

    model = DRLAgent(env).get_model("pg", device="cpu", model_kwargs=model_kwargs)

    # Without preserving nested policy_kwargs, EIIE falls back to time_window=50
    # and fails during Conv2d forward propagation on a 4-step observation.
    model.train(episodes=1)

    assert model.policy_kwargs == {**_eiie_kwargs(time_window=4), "device": "cpu"}
    assert model_kwargs == {
        "policy": EIIE,
        "batch_size": 2,
        "lr": 1e-2,
        "policy_kwargs": _eiie_kwargs(time_window=4),
    }
    assert nested_policy_kwargs == _eiie_kwargs(time_window=4)


def test_get_model_explicit_policy_kwargs_overrides_nested_without_mutation():
    env = _DummyPortfolioEnv(time_window=4)
    nested_policy_kwargs = _eiie_kwargs(time_window=4)
    model_kwargs = {
        "policy": EI3,
        "batch_size": 2,
        "lr": 1e-2,
        "policy_kwargs": nested_policy_kwargs,
    }
    explicit_policy_kwargs = _ei3_kwargs(time_window=4)

    model = DRLAgent(env).get_model(
        "pg",
        device="cpu",
        model_kwargs=model_kwargs,
        policy_kwargs=explicit_policy_kwargs,
    )
    model.train(episodes=1)

    assert isinstance(model.train_policy, EI3)
    assert model.policy_kwargs == {**_ei3_kwargs(time_window=4), "device": "cpu"}
    assert model_kwargs["policy_kwargs"] == _eiie_kwargs(time_window=4)
    assert nested_policy_kwargs == _eiie_kwargs(time_window=4)
    assert explicit_policy_kwargs == _ei3_kwargs(time_window=4)


def test_get_model_handles_none_kwargs_and_none_nested_policy_kwargs():
    env = _DummyPortfolioEnv(time_window=50)

    default_model = DRLAgent(env).get_model("pg")
    assert default_model.device == "cpu"
    assert default_model.policy_kwargs == {"device": "cpu"}

    model_kwargs = {"lr": 1e-2, "policy_kwargs": None}
    nested_none_model = DRLAgent(env).get_model(
        "pg", device="cpu", model_kwargs=model_kwargs
    )
    assert nested_none_model.policy_kwargs == {"device": "cpu"}
    assert model_kwargs == {"lr": 1e-2, "policy_kwargs": None}


def test_get_model_rejects_unknown_model_name():
    env = _DummyPortfolioEnv(time_window=4)
    model_kwargs = {"lr": 1e-2}
    policy_kwargs = _eiie_kwargs(time_window=4)

    with pytest.raises(NotImplementedError):
        DRLAgent(env).get_model(
            "unknown",
            device="cpu",
            model_kwargs=model_kwargs,
            policy_kwargs=policy_kwargs,
        )

    assert model_kwargs == {"lr": 1e-2}
    assert policy_kwargs == _eiie_kwargs(time_window=4)
