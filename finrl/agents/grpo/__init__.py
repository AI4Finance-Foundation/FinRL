"""Critic-free GRPO (DeepSeekMath, arXiv:2402.03300) for episodic FinRL tasks."""

from __future__ import annotations

from finrl.agents.grpo.advantages import compute_group_relative_advantages
from finrl.agents.grpo.agent import DRL_prediction
from finrl.agents.grpo.agent import GRPOAgent
from finrl.agents.grpo.agent import GRPOAgentWrapper
from finrl.agents.grpo.agent import GRPOConfig
from finrl.agents.grpo.losses import compute_grpo_loss
from finrl.agents.grpo.losses import compute_kl_penalty
from finrl.agents.grpo.networks import CategoricalPolicy
from finrl.agents.grpo.networks import GaussianPolicy
from finrl.agents.grpo.networks import RunningObsNormalizer

__all__ = [
    "GRPOAgent",
    "GRPOConfig",
    "GRPOAgentWrapper",
    "DRL_prediction",
    "GaussianPolicy",
    "CategoricalPolicy",
    "RunningObsNormalizer",
    "compute_group_relative_advantages",
    "compute_kl_penalty",
    "compute_grpo_loss",
]
