"""Actor-only policies and streaming observation statistics for GRPO."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from torch.distributions import Categorical
from torch.distributions import Normal

from finrl.agents.grpo.advantages import _validate_bool
from finrl.agents.grpo.advantages import _validate_float
from finrl.agents.grpo.advantages import _validate_int

_ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}


def _validate_network(hidden_sizes, activation, dropout, use_batch_norm):
    if not isinstance(hidden_sizes, (tuple, list)) or not hidden_sizes:
        raise ValueError("hidden_sizes must contain positive integers")
    for width in hidden_sizes:
        _validate_int("hidden_sizes", width, 1)
    if not isinstance(activation, str) or activation not in _ACTIVATIONS:
        raise ValueError("invalid activation")
    _validate_bool("use_batch_norm", use_batch_norm)
    _validate_float("dropout", dropout)
    if not 0 <= dropout < 1:
        raise ValueError("dropout must be in [0, 1)")


def _validate_std(init_log_std, log_std_min, log_std_max):
    _validate_float("init_log_std", init_log_std)
    _validate_float("log_std_min", log_std_min)
    _validate_float("log_std_max", log_std_max)
    if log_std_min >= log_std_max or not log_std_min <= init_log_std <= log_std_max:
        raise ValueError(
            "init_log_std must lie within ordered log_std_min and log_std_max bounds"
        )
    # Normal.log_prob divides a squared residual by twice the variance.
    limits = torch.finfo(torch.float32)
    if (
        log_std_min < math.log(limits.tiny) / 2
        or log_std_max > math.log(limits.max / 2) / 2
    ):
        raise ValueError("log_std bounds must yield representable float32 variances")


@contextmanager
def _eval_mode(module: nn.Module) -> Iterator[None]:
    """Temporarily disable dropout and batch statistics, including shared layers."""
    modes = {sub: sub.training for sub in module.modules()}
    try:
        for sub in modes:
            sub.training = False
        yield
    finally:
        # train() recurses into children, which may belong to several parents.
        for sub, previous in modes.items():
            sub.training = previous


class RunningObsNormalizer(nn.Module):
    """Batch Welford updates of the population variance of flat observations."""

    def __init__(self, obs_dim: int, clip_obs: float = 10.0, eps: float = 1e-8):
        super().__init__()
        _validate_int("obs_dim", obs_dim, 1)
        _validate_float("clip_obs", clip_obs, positive=True)
        _validate_float("eps", eps, positive=True)
        self.register_buffer("clip_obs", torch.tensor(clip_obs, dtype=torch.float64))
        self.register_buffer("eps", torch.tensor(eps, dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float64))
        self.register_buffer("var", torch.ones(obs_dim, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    def _batch(self, observations) -> torch.Tensor:
        obs = torch.as_tensor(
            observations, device=self.mean.device, dtype=torch.float64
        )
        if obs.ndim == 0 or obs.shape[-1] != self.mean.numel():
            raise ValueError("last observation dimension must match obs_dim")
        if not torch.isfinite(obs).all():
            raise ValueError("observations must be finite")
        return obs

    @torch.no_grad()
    def update(self, observations: torch.Tensor) -> None:
        """Merge a batch of flat observations into the running statistics."""
        batch = self._batch(observations).reshape(-1, self.mean.numel())
        if not len(batch):
            return
        variance, mean = torch.var_mean(batch, dim=0, unbiased=False)
        delta = mean - self.mean
        total = self.count + len(batch)
        fraction = len(batch) / total
        previous = self.count / total
        # Weight the difference before squaring. On the first batch the
        # previous weight is zero, even if the new mean exceeds sqrt(DBL_MAX).
        merged = self.var * previous + variance * fraction
        merged += (delta * (previous * fraction).sqrt()).square()
        if not torch.isfinite(merged).all():
            raise ValueError("observation variance exceeds float64 range")
        self.mean.add_(delta * fraction)
        self.var.copy_(merged)
        self.count.copy_(total)

    def normalize(self, observations: torch.Tensor) -> torch.Tensor:
        """Return clipped float32 z-scores without changing the statistics."""
        obs = self._batch(observations)
        scaled = (obs - self.mean) / torch.sqrt(self.var + self.eps)
        return scaled.clamp(-self.clip_obs, self.clip_obs).float()


def _linear(inputs: int, outputs: int, gain: float) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _trunk(
    obs_dim: int,
    hidden_sizes: tuple[int, ...],
    activation: str,
    dropout: float,
    use_batch_norm: bool,
) -> nn.Sequential:
    _validate_int("obs_dim", obs_dim, 1)
    _validate_network(hidden_sizes, activation, dropout, use_batch_norm)
    layers: list[nn.Module] = []
    for width in hidden_sizes:
        layers.append(_linear(obs_dim, width, math.sqrt(2)))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(width))
        layers.append(_ACTIVATIONS[activation]())
        if dropout:
            layers.append(nn.Dropout(dropout))
        obs_dim = width
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian over raw actions with a separate Box projection."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_low=-math.inf,
        action_high=math.inf,
        hidden_sizes: tuple[int, ...] = (64, 64),
        activation: str = "tanh",
        *,
        state_dependent_std: bool = False,
        init_log_std: float = 0.0,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        super().__init__()
        _validate_int("action_dim", action_dim, 1)
        _validate_bool("state_dependent_std", state_dependent_std)
        _validate_std(init_log_std, log_std_min, log_std_max)
        self.trunk = _trunk(obs_dim, hidden_sizes, activation, dropout, use_batch_norm)
        self.mean_head = _linear(hidden_sizes[-1], action_dim, 0.01)
        for name, bound in (("low", action_low), ("high", action_high)):
            tensor = torch.as_tensor(bound).detach().flatten()
            if tensor.numel() not in (1, action_dim):
                raise ValueError(f"action_{name} must be scalar or match action_dim")
            if tensor.dtype != torch.float64:
                tensor = tensor.float()
            tensor = tensor.expand(action_dim).clone()
            self.register_buffer(f"action_{name}", tensor)
            self.register_buffer(f"has_finite_{name}", tensor.isfinite())

        if (
            not (self.action_low <= self.action_high).all()
            or self.action_low.isposinf().any()
            or self.action_high.isneginf().any()
        ):
            raise ValueError(
                "action_low and action_high must define nonempty real intervals"
            )
        bounded = self.has_finite_low & self.has_finite_high
        low = self.action_low.masked_fill(~bounded, 0.0)
        high = self.action_high.masked_fill(~bounded, 0.0)
        midpoint = low * 0.5 + high * 0.5
        limit = torch.finfo(self.mean_head.bias.dtype).max
        with torch.no_grad():
            self.mean_head.bias.copy_(midpoint.clamp(-limit, limit))

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.state_dependent_std = state_dependent_std
        if state_dependent_std:
            self.log_std_head = _linear(hidden_sizes[-1], action_dim, 0.01)
            nn.init.constant_(self.log_std_head.bias, init_log_std)
        else:
            self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def scale_action_to_env(self, raw_action: torch.Tensor) -> torch.Tensor:
        """Clip raw samples to the Box bounds, preserving unbounded dimensions."""
        return raw_action.clamp(self.action_low, self.action_high)

    def distribution(self, obs: torch.Tensor) -> Normal:
        """Return independent Gaussian distributions before action clipping."""
        features = self.trunk(obs)
        log_std = (
            self.log_std_head(features) if self.state_dependent_std else self.log_std
        )
        std = log_std.clamp(self.log_std_min, self.log_std_max).exp()
        return Normal(self.mean_head(features), std)

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return clipped actions, raw samples and their joint raw log probabilities."""
        dist = self.distribution(obs)
        raw = dist.mean if deterministic else dist.sample()
        return self.scale_action_to_env(raw), raw, dist.log_prob(raw).sum(dim=-1)

    def evaluate_actions(
        self, obs: torch.Tensor, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate joint log probability and entropy in raw action space."""
        dist = self.distribution(obs)
        return dist.log_prob(raw_actions).sum(dim=-1), dist.entropy().sum(dim=-1)


class CategoricalPolicy(nn.Module):
    """Categorical actor over zero-based discrete action indices."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (64, 64),
        activation: str = "tanh",
        *,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
    ):
        super().__init__()
        _validate_int("action_dim", action_dim, 1)
        self.trunk = _trunk(obs_dim, hidden_sizes, activation, dropout, use_batch_norm)
        self.logits_head = _linear(hidden_sizes[-1], action_dim, 0.01)

    def distribution(self, obs: torch.Tensor) -> Categorical:
        """Return the distribution over zero-based action indices."""
        return Categorical(logits=self.logits_head(self.trunk(obs)))

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return indices for execution and storage, and their log probabilities."""
        dist = self.distribution(obs)
        action = dist.logits.argmax(dim=-1) if deterministic else dist.sample()
        return action, action, dist.log_prob(action)

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate zero-based indices before adding the environment's start offset."""
        dist = self.distribution(obs)
        return dist.log_prob(actions), dist.entropy()
