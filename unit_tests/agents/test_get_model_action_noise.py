from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise

from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.agents.stablebaselines3.models import DRLEnsembleAgent


@pytest.fixture(scope="module")
def env():
    return gym.make("Pendulum-v1")


def test_drl_agent_get_model_accepts_action_noise_instances(env):
    agent = DRLAgent(env=env)

    normal_noise = NormalActionNoise(mean=np.zeros(1), sigma=0.5 * np.ones(1))
    ddpg_kwargs = {"action_noise": normal_noise}
    ddpg = agent.get_model("ddpg", model_kwargs=ddpg_kwargs, verbose=0)
    assert ddpg.action_noise is normal_noise
    assert ddpg.action_noise._sigma == pytest.approx([0.5])
    assert ddpg_kwargs["action_noise"] is normal_noise

    ou_noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(1), sigma=0.3 * np.ones(1))
    td3 = agent.get_model("td3", model_kwargs={"action_noise": ou_noise}, verbose=0)
    assert td3.action_noise is ou_noise
    assert td3.action_noise._sigma == pytest.approx([0.3])


def test_drl_agent_get_model_accepts_none_action_noise(env):
    agent = DRLAgent(env=env)
    ddpg_kwargs = {"action_noise": None}
    ddpg = agent.get_model("ddpg", model_kwargs=ddpg_kwargs, verbose=0)
    assert ddpg.action_noise is None
    assert ddpg_kwargs == {"action_noise": None}


def test_drl_agent_get_model_still_resolves_string_noise_names(env):
    agent = DRLAgent(env=env)
    kwargs = {"action_noise": "normal"}
    ddpg = agent.get_model("ddpg", model_kwargs=kwargs, verbose=0)
    assert isinstance(ddpg.action_noise, NormalActionNoise)
    assert ddpg.action_noise._sigma == pytest.approx([0.1])
    assert kwargs == {"action_noise": "normal"}

    with pytest.raises(KeyError):
        agent.get_model("ddpg", model_kwargs={"action_noise": "unknown"}, verbose=0)


def test_ensemble_get_model_accepts_action_noise_instance_and_none(env):
    normal_noise = NormalActionNoise(mean=np.zeros(1), sigma=0.25 * np.ones(1))
    td3 = DRLEnsembleAgent.get_model(
        "td3", env, model_kwargs={"action_noise": normal_noise}, verbose=0
    )
    assert td3.action_noise is normal_noise
    assert td3.action_noise._sigma == pytest.approx([0.25])

    ddpg = DRLEnsembleAgent.get_model(
        "ddpg", env, model_kwargs={"action_noise": None}, verbose=0
    )
    assert ddpg.action_noise is None
