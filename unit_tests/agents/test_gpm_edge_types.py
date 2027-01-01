from __future__ import annotations

import numpy as np
import pytest
import torch

from finrl.agents.portfolio_optimization.algorithms import PolicyGradient
from finrl.agents.portfolio_optimization.architectures import GPM


pytest.importorskip("torch_geometric")


@pytest.fixture(autouse=True)
def _seed_torch():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        yield


class _DummyGraphEnv:
    def __init__(self, episode_length=4, portfolio_size=3, time_window=4):
        self.episode_length = episode_length
        self.portfolio_size = portfolio_size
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
                [1.0, 1.02, 0.99, 1.01],
                dtype=np.float32,
            ),
            "trf_mu": 1.0,
        }
        return self._observation(), 0.0, done, info

    def _observation(self):
        base = np.linspace(
            0.9,
            1.1,
            3 * self.portfolio_size * self.time_window,
            dtype=np.float32,
        )
        return base.reshape(3, self.portfolio_size, self.time_window) + (
            0.01 * self._step
        )


@pytest.mark.parametrize(
    ("raw_edge_type", "expected_mapped", "canonical"),
    [
        (np.array([0, 1, 2]), [0, 1, 2], [0, 1, 2]),
        (np.array([1, 2, 3]), [0, 1, 2], [0, 1, 2]),
        (np.array([0, 2, 5]), [0, 1, 2], [0, 1, 2]),
        (np.array([2, 0, 2]), [1, 0, 1], [1, 0, 1]),
        (np.array([2, 2, 2]), [0, 0, 0], [0, 0, 0]),
        (np.array([-1, 0, 1]), [0, 1, 2], [0, 1, 2]),
        (torch.tensor([1, 3, 2], dtype=torch.int32), [0, 2, 1], [0, 2, 1]),
        ([1, 3, 2], [0, 2, 1], [0, 2, 1]),
    ],
)
def test_gpm_remaps_noncontiguous_edge_types(raw_edge_type, expected_mapped, canonical):
    ref = GPM(
        edge_index=np.array([[0, 1, 2], [1, 2, 0]]),
        edge_type=np.array(canonical),
        nodes_to_select=[0, 1, 2],
        initial_features=3,
        k_short=2,
        k_medium=3,
        conv_mid_features=2,
        conv_final_features=4,
        time_window=4,
    )
    model = GPM(
        edge_index=np.array([[0, 1, 2], [1, 2, 0]]),
        edge_type=raw_edge_type,
        nodes_to_select=[0, 1, 2],
        initial_features=3,
        k_short=2,
        k_medium=3,
        conv_mid_features=2,
        conv_final_features=4,
        time_window=4,
    )
    model.load_state_dict(ref.state_dict())
    obs = torch.linspace(0.9, 1.1, 3 * 3 * 4, dtype=torch.float32).reshape(1, 3, 3, 4)
    last_action = torch.tensor([[0.1, 0.3, 0.3, 0.3]], dtype=torch.float32)

    ref_out = ref.mu(obs, last_action)
    out = model.mu(obs, last_action)
    assert model.edge_type.dtype == torch.long
    assert model.edge_type.tolist() == expected_mapped
    assert torch.isfinite(out).all()
    assert out.sum().item() == pytest.approx(1.0, abs=1e-6)
    torch.testing.assert_close(out, ref_out)


def test_gpm_accepts_python_list_edge_index():
    model = GPM(
        edge_index=[[0, 1, 2], [1, 2, 0]],
        edge_type=[1, 3, 2],
        nodes_to_select=[0, 1, 2],
        initial_features=3,
        k_short=2,
        k_medium=3,
        conv_mid_features=2,
        conv_final_features=4,
        time_window=4,
    )
    assert model.edge_index.tolist() == [[0, 1, 2], [1, 2, 0]]
    assert model.edge_type.tolist() == [0, 2, 1]


def test_gpm_policy_gradient_trains_with_noncontiguous_edge_type():
    env = _DummyGraphEnv(episode_length=4)
    agent = PolicyGradient(
        env,
        policy=GPM,
        policy_kwargs={
            "edge_index": np.array([[0, 1, 2], [1, 2, 0]]),
            "edge_type": np.array([2, 5, 2]),
            "nodes_to_select": [0, 1, 2],
            "initial_features": 3,
            "k_short": 2,
            "k_medium": 3,
            "conv_mid_features": 2,
            "conv_final_features": 4,
            "time_window": 4,
        },
        batch_size=2,
        lr=1e-2,
    )
    before = [p.detach().clone() for p in agent.train_policy.parameters()]
    agent.train(episodes=1)
    assert len(agent.train_buffer) == 0
    assert all(torch.isfinite(p).all() for p in agent.train_policy.parameters())
    assert any(
        not torch.equal(b, a.detach())
        for b, a in zip(before, agent.train_policy.parameters())
    )
