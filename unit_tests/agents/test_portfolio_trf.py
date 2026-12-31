from __future__ import annotations

import numpy as np
import pytest

from finrl.agents.portfolio_optimization.algorithms import PolicyGradient


class _OneStepEnv:
    episode_length = 1
    portfolio_size = 1

    def __init__(self, **info):
        self.info = {"price_variation": np.array([1.0, 1.02]), **info}

    def reset(self):
        return np.ones((3, 1, 3), dtype=np.float32)

    def step(self, action):
        return self.reset(), 0.0, True, self.info


def test_train_without_transaction_remainder():
    agent = PolicyGradient(_OneStepEnv(), policy_kwargs={"time_window": 3})

    agent.train(episodes=1)

    assert len(agent.train_buffer) == 0


@pytest.mark.parametrize("info, expected", [({}, 1.0), ({"trf_mu": 0.999}, 0.999)])
def test_evaluation_stores_transaction_remainder(info, expected):
    env = _OneStepEnv(**info)
    agent = PolicyGradient(env, policy_kwargs={"time_window": 3})

    agent.test(env)

    (experience,) = agent.test_buffer.sample()
    assert experience[-1] == expected
