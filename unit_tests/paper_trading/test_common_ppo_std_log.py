from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from finrl.meta.paper_trading.common import AgentPPO


@pytest.fixture(autouse=True)
def _preserve_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        yield


class _DummyEnv:
    def __init__(self, state_dim: int, action_dim: int):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.rng = np.random.default_rng(0)

    def reset(self):
        return self.rng.normal(size=self.state_dim).astype(np.float32), {}

    def step(self, action):
        next_state = self.rng.normal(size=self.state_dim).astype(np.float32)
        reward = float(np.sum(action))
        return next_state, reward, False, False, {}


def _make_agent(state_dim: int = 4, action_dim: int = 2) -> AgentPPO:
    agent = AgentPPO(
        net_dims=[16], state_dim=state_dim, action_dim=action_dim, gpu_id=-1
    )
    agent.batch_size = 4
    agent.repeat_times = 1.0
    return agent


def test_update_net_logs_trained_action_std_log():
    env = _DummyEnv(state_dim=4, action_dim=2)
    agent = _make_agent(state_dim=4, action_dim=2)
    agent.states = env.reset()[0][np.newaxis, :]

    with torch.no_grad():
        agent.act.action_std_log.copy_(
            torch.tensor([[-1.5, -0.5]], dtype=torch.float32)
        )

    buffer = agent.explore_env(env, horizon_len=16)
    _, _, logged_std = agent.update_net(buffer)
    expected_std = agent.act.action_std_log.detach().mean().item()

    assert expected_std != 0.0
    assert logged_std == pytest.approx(expected_std, abs=1e-6)


def test_update_net_logs_updated_nonzero_action_std_log_from_zero_init():
    env = _DummyEnv(state_dim=4, action_dim=2)
    agent = _make_agent(state_dim=4, action_dim=2)
    agent.states = env.reset()[0][np.newaxis, :]

    buffer = agent.explore_env(env, horizon_len=16)
    _, _, logged_std = agent.update_net(buffer)
    expected_std = agent.act.action_std_log.detach().mean().item()

    assert abs(expected_std) > 0.0
    assert logged_std == pytest.approx(expected_std, abs=1e-6)


def test_update_net_falls_back_to_zero_without_action_std_log():
    agent = _make_agent(state_dim=4, action_dim=2)
    agent.states = np.zeros((1, 4), dtype=np.float32)
    agent.act = SimpleNamespace(
        get_logprob_entropy=lambda state, action: (
            torch.zeros(state.shape[0], requires_grad=True),
            torch.ones(state.shape[0], requires_grad=True),
        )
    )
    agent.act_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0)

    states = torch.zeros((8, 4), dtype=torch.float32)
    actions = torch.zeros((8, 2), dtype=torch.float32)
    logprobs = torch.zeros(8, dtype=torch.float32)
    rewards = torch.ones((8, 1), dtype=torch.float32)
    undones = torch.ones((8, 1), dtype=torch.float32)

    _, _, logged_std = agent.update_net((states, actions, logprobs, rewards, undones))

    assert logged_std == 0.0
