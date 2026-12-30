from __future__ import annotations

import numpy as np
import pytest
import torch

from finrl.agents.fasttd3.networks import DistributionalCritic
from finrl.agents.fasttd3.networks import project_distribution
from finrl.agents.fasttd3.networks import q_values


def test_project_distribution_runs_under_cpu_bfloat16_autocast():
    torch.manual_seed(0)
    n_atoms = 101
    v_min, v_max = -5.0, 5.0
    support = torch.linspace(v_min, v_max, n_atoms)
    critic1 = DistributionalCritic(4, 2, (16,), n_atoms)
    critic2 = DistributionalCritic(4, 2, (16,), n_atoms)
    obs = torch.randn(8, 4)
    actions = torch.randn(8, 2)
    rewards = torch.randn(8)
    dones = (torch.rand(8) > 0.7).float()

    with torch.no_grad(), torch.autocast(
        device_type="cpu", dtype=torch.bfloat16, enabled=True
    ):
        probs1 = critic1(obs, actions)
        probs2 = critic2(obs, actions)
        q1 = q_values(probs1, support)
        q2 = q_values(probs2, support)
        next_probs = torch.where((q1 <= q2).unsqueeze(-1), probs1, probs2)
        assert next_probs.dtype == torch.bfloat16

        target = project_distribution(
            rewards,
            dones,
            next_probs,
            support=support,
            gamma=0.99,
            v_min=v_min,
            v_max=v_max,
        )

    assert target.dtype == torch.float32
    assert (target >= -1e-6).all()
    assert torch.allclose(target.sum(dim=-1), next_probs.float().sum(dim=-1), atol=1e-5)

    reference = project_distribution(
        rewards,
        dones,
        next_probs.float(),
        support=support,
        gamma=0.99,
        v_min=v_min,
        v_max=v_max,
    )
    assert torch.allclose(target, reference, atol=1e-6)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        logits = critic1.logits(obs, actions)
        loss = -(target * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_project_distribution_supports_low_precision_inputs(dtype):
    torch.manual_seed(1)
    n_atoms = 11
    v_min, v_max = -5.0, 5.0
    support = torch.linspace(v_min, v_max, n_atoms, dtype=dtype)
    next_probs = torch.softmax(torch.randn(8, n_atoms), dim=-1).to(dtype)
    rewards = (torch.randn(8) * 3.0).to(dtype)
    dones = (torch.rand(8) > 0.7).to(dtype)

    target = project_distribution(
        rewards,
        dones,
        next_probs,
        support=support,
        gamma=0.9,
        v_min=v_min,
        v_max=v_max,
    )

    assert target.dtype == dtype
    assert (target >= 0).all()
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    assert torch.allclose(
        target.float().sum(dim=-1), next_probs.float().sum(dim=-1), atol=tol
    )


def test_project_distribution_bfloat16_preserves_mass_above_256_atoms():
    n_atoms = 301
    v_min, v_max = -5.0, 5.0
    support = torch.linspace(v_min, v_max, n_atoms, dtype=torch.bfloat16)
    next_probs = torch.zeros(1, n_atoms, dtype=torch.bfloat16)
    next_probs[0, 258] = 1.0
    rewards = torch.tensor([0.0], dtype=torch.bfloat16)
    dones = torch.tensor([0.0], dtype=torch.bfloat16)

    target = project_distribution(
        rewards,
        dones,
        next_probs,
        support=support,
        gamma=1.0,
        v_min=v_min,
        v_max=v_max,
    )

    assert target.dtype == torch.bfloat16
    assert torch.allclose(target.float().sum(dim=-1), torch.ones(1), atol=1e-2)


def test_project_distribution_supports_float64_and_mixed_float64_inputs():
    n_atoms = 11
    v_min, v_max = -5.0, 5.0
    support = torch.linspace(v_min, v_max, n_atoms)
    next_probs = torch.zeros(1, n_atoms, dtype=torch.float32)
    next_probs[0, 5] = 1.0
    rewards = torch.from_numpy(np.array([0.25], dtype=np.float64))
    dones = torch.zeros(1, dtype=torch.float32)

    mixed = project_distribution(
        rewards,
        dones,
        next_probs,
        support=support,
        gamma=0.9,
        v_min=v_min,
        v_max=v_max,
    )
    pure_fp64 = project_distribution(
        rewards,
        dones.double(),
        next_probs.double(),
        support=support.double(),
        gamma=0.9,
        v_min=v_min,
        v_max=v_max,
    )

    for target in (mixed, pure_fp64):
        assert target.dtype == torch.float64
        assert torch.allclose(
            target[0, 5], torch.tensor(0.75, dtype=torch.float64), atol=1e-12
        )
        assert torch.allclose(
            target[0, 6], torch.tensor(0.25, dtype=torch.float64), atol=1e-12
        )
        assert torch.allclose(
            target.sum(dim=-1), torch.ones(1, dtype=torch.float64), atol=1e-12
        )
    assert torch.allclose(mixed, pure_fp64, atol=1e-12)


def test_project_distribution_accepts_boolean_dones():
    n_atoms = 11
    v_min, v_max = -5.0, 5.0
    support = torch.linspace(v_min, v_max, n_atoms)
    next_probs = torch.zeros(2, n_atoms)
    next_probs[:, 0] = 1.0
    rewards = torch.tensor([1.0, 2.0])
    dones_bool = torch.tensor([False, True])
    dones_float = torch.tensor([0.0, 1.0])

    actual = project_distribution(
        rewards,
        dones_bool,
        next_probs,
        support=support,
        gamma=0.9,
        v_min=v_min,
        v_max=v_max,
    )
    expected = project_distribution(
        rewards,
        dones_float,
        next_probs,
        support=support,
        gamma=0.9,
        v_min=v_min,
        v_max=v_max,
    )

    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
