"""Critic-free Group Relative Policy Optimization for Gymnasium and FinRL."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from typing import Literal

import numpy as np
import torch
from gymnasium import spaces
from gymnasium.vector import VectorEnv
from torch import nn

from finrl.agents.grpo.advantages import _validate_advantages
from finrl.agents.grpo.advantages import _validate_bool
from finrl.agents.grpo.advantages import _validate_float
from finrl.agents.grpo.advantages import _validate_int
from finrl.agents.grpo.advantages import compute_group_relative_advantages
from finrl.agents.grpo.losses import _validate_loss_options
from finrl.agents.grpo.losses import compute_grpo_loss
from finrl.agents.grpo.losses import compute_kl_penalty
from finrl.agents.grpo.networks import _eval_mode
from finrl.agents.grpo.networks import _validate_network
from finrl.agents.grpo.networks import _validate_std
from finrl.agents.grpo.networks import CategoricalPolicy
from finrl.agents.grpo.networks import GaussianPolicy
from finrl.agents.grpo.networks import RunningObsNormalizer

Callback = Callable[[dict[str, Any]], bool | None]


def _validate_optional_int(
    name: str, value: int | None, minimum: int | None = None
) -> None:
    if value is not None:
        _validate_int(name, value, minimum)


def _validate_optional_float(name: str, value: float | None) -> None:
    if value is not None:
        _validate_float(name, value, positive=True)


@dataclass
class GRPOConfig:
    """GRPO settings. Set std_normalize=False for Dr. GRPO-style centering."""

    group_size: int = 8
    episodes_per_update: int | None = None
    advantage_mode: Literal["episode", "rtg"] = "episode"
    score_mode: Literal["return", "sharpe"] = "return"
    std_normalize: bool = True
    mask_incomplete_episodes: bool = True
    adv_clip: float | None = None
    gamma: float = 0.99
    learning_rate: float = 3e-4
    lr_schedule: Literal["constant", "linear"] = "constant"
    clip_range: float = 0.2
    clip_range_high: float | None = None
    ratio_clip_low: float | None = None
    ratio_clip_high: float | None = None
    kl_beta: float = 0.0
    kl_estimator: Literal["k3", "k2", "k1"] = "k3"
    ref_update_interval: int | None = None
    ent_coef: float = 0.0
    target_kl: float | None = None
    n_epochs: int = 4
    batch_size: int = 64
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: Literal["tanh", "relu", "silu", "gelu"] = "tanh"
    state_dependent_std: bool = False
    init_log_std: float = 0.0
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    dropout: float = 0.0
    use_batch_norm: bool = False
    normalize_obs: bool = False
    obs_clip: float = 10.0
    eps: float = 1e-8
    sharpe_eps: float = 1e-8
    seed: int | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        _validate_advantages(
            self.group_size,
            self.gamma,
            self.advantage_mode,
            self.score_mode,
            self.adv_clip,
            self.eps,
            self.sharpe_eps,
        )
        _validate_optional_int("episodes_per_update", self.episodes_per_update, 1)
        _validate_optional_int("ref_update_interval", self.ref_update_interval, 1)
        _validate_optional_int("seed", self.seed)
        _validate_int("n_epochs", self.n_epochs, 1)
        _validate_int("batch_size", self.batch_size, 1)
        if not isinstance(self.hidden_sizes, tuple):
            raise ValueError("hidden_sizes must be a non-empty tuple")
        _validate_network(
            self.hidden_sizes, self.activation, self.dropout, self.use_batch_norm
        )
        _validate_std(self.init_log_std, self.log_std_min, self.log_std_max)
        _validate_loss_options(
            self.clip_range,
            self.clip_range_high,
            self.ratio_clip_low,
            self.ratio_clip_high,
            self.kl_beta,
            self.ent_coef,
            self.kl_estimator,
        )
        for name in (
            "std_normalize",
            "mask_incomplete_episodes",
            "state_dependent_std",
            "normalize_obs",
        ):
            _validate_bool(name, getattr(self, name))
        for name in ("learning_rate", "max_grad_norm", "obs_clip"):
            _validate_float(name, getattr(self, name), positive=True)
        _validate_optional_float("target_kl", self.target_kl)
        if self.lr_schedule not in ("constant", "linear"):
            raise ValueError("invalid lr_schedule")
        if not isinstance(self.device, str):
            raise ValueError("device must be a string")
        if self.device != "auto":
            try:
                torch.device(self.device)
            except (RuntimeError, ValueError) as error:
                raise ValueError(f"invalid device {self.device!r}") from error

    @property
    def effective_episodes_per_update(self) -> int:
        """Default to one group per rollout unless explicitly overridden."""
        return (
            self.group_size
            if self.episodes_per_update is None
            else self.episodes_per_update
        )

    @property
    def effective_ratio_clip_low(self) -> float:
        """Return the lower importance ratio bound."""
        return (
            1.0 - float(self.clip_range)
            if self.ratio_clip_low is None
            else self.ratio_clip_low
        )

    @property
    def effective_ratio_clip_high(self) -> float:
        """Return the upper importance ratio bound."""
        if self.ratio_clip_high is not None:
            return self.ratio_clip_high
        return 1.0 + float(
            self.clip_range if self.clip_range_high is None else self.clip_range_high
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings to weights-only compatible Python values."""
        settings = asdict(self)
        for key, value in settings.items():
            if isinstance(value, Real) and not isinstance(value, int):
                settings[key] = float(value)
            elif isinstance(value, str):
                settings[key] = str(value)
        return settings

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GRPOConfig:
        """Validate and restore a serialized configuration."""
        return cls(**data)


def _unpack_reset(reset_output):
    if (
        isinstance(reset_output, tuple)
        and len(reset_output) == 2
        and isinstance(reset_output[1], dict)
    ):
        return reset_output[0]
    return reset_output


def _unpack_step(step_output):
    if len(step_output) == 5:
        obs, reward, terminated, truncated, info = step_output
        return obs, reward, np.logical_or(terminated, truncated), info
    return step_output


def _unwrap(module: nn.Module) -> nn.Module:
    return getattr(module, "_orig_mod", module)


def _space_spec(space: spaces.Space) -> dict[str, Any]:
    if isinstance(space, spaces.Discrete):
        spec = {"n": int(space.n), "start": int(space.start)}
        # Older Gymnasium versions only support the default int64 dtype.
        if space.dtype != np.int64:
            spec["dtype"] = space.dtype.str
        return spec
    return {
        "low": torch.tensor(space.low),
        "high": torch.tensor(space.high),
        "dtype": space.dtype.str,
    }


def _restore_space(spec: dict[str, Any]) -> spaces.Space:
    if "n" in spec:
        return spaces.Discrete(**spec)
    return spaces.Box(
        spec["low"].cpu().numpy(),
        spec["high"].cpu().numpy(),
        dtype=np.dtype(spec["dtype"]),
    )


def _same_space(actual, expected) -> bool:
    # Box.__eq__ tolerates small changes that can invalidate saved action bounds.
    if isinstance(expected, spaces.Box):
        return (
            isinstance(actual, spaces.Box)
            and actual.dtype == expected.dtype
            and np.array_equal(actual.low, expected.low)
            and np.array_equal(actual.high, expected.high)
        )
    return actual == expected


@dataclass
class _Rollout:
    observations: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: np.ndarray
    dones: np.ndarray
    segment_ends: np.ndarray | None = None


class GRPOAgent:
    """On-policy actor trained against relative returns from groups of episodes."""

    def __init__(self, env, config: GRPOConfig | None = None, **kwargs):
        if config is not None and kwargs:
            raise ValueError("pass either config or keyword settings")
        self.config = cfg = config if config is not None else GRPOConfig(**kwargs)
        self.env = env
        self.vectorized = isinstance(env, VectorEnv)
        self.num_envs = env.num_envs if self.vectorized else 1
        self.observation_space = (
            env.single_observation_space if self.vectorized else env.observation_space
        )
        self.action_space = (
            env.single_action_space if self.vectorized else env.action_space
        )
        if not isinstance(self.observation_space, spaces.Box):
            raise TypeError("GRPO requires a Box observation_space")
        if not isinstance(self.action_space, (spaces.Box, spaces.Discrete)):
            raise TypeError("GRPO requires a Box or Discrete action_space")

        device = cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        seed = None if cfg.seed is None else cfg.seed % (2**64)
        if seed is not None:
            torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)
        self.obs_dim = math.prod(self.observation_space.shape)
        network = dict(
            hidden_sizes=cfg.hidden_sizes,
            activation=cfg.activation,
            dropout=cfg.dropout,
            use_batch_norm=cfg.use_batch_norm,
        )
        space = self.action_space
        if isinstance(space, spaces.Box):
            self.policy = GaussianPolicy(
                self.obs_dim,
                math.prod(space.shape),
                space.low,
                space.high,
                state_dependent_std=cfg.state_dependent_std,
                init_log_std=cfg.init_log_std,
                log_std_min=cfg.log_std_min,
                log_std_max=cfg.log_std_max,
                **network,
            )
        else:
            self.policy = CategoricalPolicy(self.obs_dim, int(space.n), **network)
        self.policy.to(self.device)
        self.ref_policy = None
        if cfg.kl_beta > 0:
            self.sync_ref_policy()
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=float(cfg.learning_rate)
        )
        self.obs_normalizer = (
            RunningObsNormalizer(self.obs_dim, cfg.obs_clip).to(self.device)
            if cfg.normalize_obs
            else None
        )
        self.num_timesteps = 0
        self.num_episodes = 0
        self.update_count = 0
        self.training_history: list[dict[str, float]] = []

    def sync_ref_policy(self) -> None:
        """Snapshot all policy parameters and buffers, keeping the reference frozen."""
        actor = _unwrap(self.policy)
        if self.ref_policy is None:
            self.ref_policy = copy.deepcopy(actor)
        else:
            _unwrap(self.ref_policy).load_state_dict(actor.state_dict())
        self.ref_policy.requires_grad_(False).eval()

    def _observations(self, observation, *, update: bool) -> torch.Tensor:
        # Copy before stepping, since environments may reuse their observation buffer.
        array = np.asarray(observation)
        shape = self.observation_space.shape
        if array.shape != shape and (not array.ndim or array.shape[1:] != shape):
            raise ValueError(f"unexpected observation shape {array.shape}")
        dtype = torch.float64 if self.obs_normalizer is not None else torch.float32
        obs = torch.tensor(
            np.ascontiguousarray(array), device=self.device, dtype=dtype
        ).reshape(-1, self.obs_dim)
        if self.obs_normalizer is not None:
            if update:
                self.obs_normalizer.update(obs)
            obs = self.obs_normalizer.normalize(obs)
        return obs

    def _env_actions(self, actions: torch.Tensor, *, single: bool):
        values = actions.cpu().numpy()
        space = self.action_space
        if isinstance(space, spaces.Discrete):
            values = values.astype(space.dtype) + space.start
            return int(values[0]) if single else values
        values = values.reshape((len(values), *space.shape)).astype(space.dtype)
        np.clip(values, space.low, space.high, out=values)
        return values.reshape(space.shape) if single else values

    @torch.no_grad()
    def predict(
        self, observation, state=None, episode_start=None, deterministic: bool = True
    ) -> tuple[np.ndarray | int, None]:
        """Predict one action or a batch without updating observation statistics."""
        single = np.shape(observation) == self.observation_space.shape
        obs = self._observations(observation, update=False)
        with _eval_mode(self.policy):
            actions, _, _ = self.policy.act(obs, deterministic=deterministic)
        return self._env_actions(actions, single=single), None

    def _reset(self, mask: np.ndarray | None = None):
        options = {} if mask is None else {"options": {"reset_mask": mask.copy()}}
        if self.config.seed is None:
            return _unpack_reset(self.env.reset(**options))
        seed = int(self._rng.integers(0, 2**31 - 1))
        try:
            return _unpack_reset(self.env.reset(seed=seed, **options))
        except TypeError as exc:
            if "unexpected keyword argument 'seed'" not in str(exc):
                raise
            return _unpack_reset(self.env.reset(**options))

    @torch.no_grad()
    def _collect(self, episodes: int, steps: int | None) -> _Rollout:
        """Pack trajectories in completion order for cross-worker comparison.

        Reserve one episode per active worker. A vector step is indivisible,
        so only retain transitions belonging to the requested budget.
        """
        _validate_int("episodes", episodes, 1)
        _validate_optional_int("steps", steps, 1)
        observation = self._reset()
        observations, actions, log_probs, rewards = [], [], [], []
        pending = [[] for _ in range(self.num_envs)]
        completed = []
        active = list(range(min(episodes, self.num_envs)))
        unassigned = episodes - len(active)
        mode = getattr(self.env, "autoreset_mode", None)
        if self.vectorized and mode is None:
            mode = self.env.metadata.get("autoreset_mode")
        mode = getattr(mode, "value", mode)
        with _eval_mode(self.policy):
            while active and (steps is None or steps > 0):
                if steps is not None:
                    active = active[:steps]
                    steps -= len(active)
                batch = (
                    np.asarray(observation)[active] if self.vectorized else observation
                )
                obs = self._observations(batch, update=True)
                env_action, raw, log_prob = self.policy.act(obs)
                if self.vectorized and len(active) < self.num_envs:
                    # Idle workers still need a legal action for VectorEnv.step.
                    padded = (
                        env_action[:1]
                        .expand(self.num_envs, *env_action.shape[1:])
                        .clone()
                    )
                    padded[active] = env_action
                    env_action = padded
                inputs = self._env_actions(env_action, single=not self.vectorized)
                observation, reward, done, _ = _unpack_step(self.env.step(inputs))
                observations.append(obs)
                actions.append(raw)
                log_probs.append(log_prob)
                done = np.atleast_1d(done)
                reward = np.atleast_1d(reward)
                for worker in active.copy():
                    pending[worker].append(len(rewards))
                    rewards.append(float(reward[worker]))
                    if done[worker]:
                        completed.append(pending[worker])
                        pending[worker] = []
                        if unassigned:
                            unassigned -= 1
                        else:
                            active.remove(worker)
                if active and steps != 0 and done.any():
                    if not self.vectorized:
                        observation = self._reset()
                    elif mode in ("NextStep", "Disabled"):
                        # Reset only finished workers before the next real transition.
                        observation = self._reset(done)

        self.num_timesteps += len(rewards)
        self.num_episodes += len(completed)
        # Keep unfinished workers separate even when partial outcomes are enabled.
        partial = [indices for indices in pending if indices]
        segments = completed + partial
        order = [i for segment in segments for i in segment]
        dones = np.zeros(len(order), dtype=bool)
        ends = np.cumsum([len(segment) for segment in segments]) - 1
        dones[ends[: len(completed)]] = True
        segment_ends = np.zeros_like(dones)
        segment_ends[ends] = True
        indices = torch.tensor(order, device=self.device)
        return _Rollout(
            torch.cat(observations)[indices],
            torch.cat(actions)[indices],
            torch.cat(log_probs)[indices],
            np.asarray(rewards)[order],
            dones,
            segment_ends,
        )

    def _update(self, rollout: _Rollout) -> dict[str, float] | None:
        cfg = self.config
        advantages, info = compute_group_relative_advantages(
            rollout.rewards,
            rollout.dones,
            segment_ends=rollout.segment_ends,
            group_size=cfg.group_size,
            gamma=cfg.gamma,
            mode=cfg.advantage_mode,
            score_mode=cfg.score_mode,
            std_normalize=cfg.std_normalize,
            mask_incomplete_episodes=cfg.mask_incomplete_episodes,
            adv_clip=cfg.adv_clip,
            eps=cfg.eps,
            sharpe_eps=cfg.sharpe_eps,
            return_info=True,
        )
        valid = np.flatnonzero(info["valid_mask"])
        if not len(valid):
            return None
        adv = torch.as_tensor(advantages, device=self.device)
        reference = None
        if self.ref_policy is not None and cfg.kl_beta > 0:
            with torch.no_grad(), _eval_mode(self.ref_policy):
                reference, _ = self.ref_policy.evaluate_actions(
                    rollout.observations, rollout.raw_actions
                )

        totals = dict.fromkeys(
            ("loss", "policy_loss", "kl_loss", "entropy", "approx_kl", "clip_fraction"),
            0.0,
        )
        samples = 0
        early_stopped = False
        for _ in range(cfg.n_epochs):
            self._rng.shuffle(valid)
            for start in range(0, len(valid), cfg.batch_size):
                idx = torch.as_tensor(
                    valid[start : start + cfg.batch_size], device=self.device
                )
                old = rollout.old_log_probs[idx]
                # Compare the same inference policy used to collect the rollout.
                # A rejected batch must not mutate BatchNorm running statistics.
                check_eval = cfg.target_kl is not None and (
                    cfg.use_batch_norm or cfg.dropout
                )
                singleton = cfg.use_batch_norm and len(idx) == 1
                with (
                    _eval_mode(self.policy)
                    if singleton or check_eval
                    else nullcontext()
                ):
                    new, entropy = self.policy.evaluate_actions(
                        rollout.observations[idx], rollout.raw_actions[idx]
                    )
                if cfg.target_kl is not None:
                    with torch.no_grad():
                        approx_kl = compute_kl_penalty(new, old).mean().item()
                    if approx_kl > cfg.target_kl:
                        early_stopped = True
                        break
                    if check_eval and not singleton:
                        new, entropy = self.policy.evaluate_actions(
                            rollout.observations[idx], rollout.raw_actions[idx]
                        )

                loss, metrics = compute_grpo_loss(
                    new,
                    old,
                    adv[idx],
                    ratio_clip_low=cfg.effective_ratio_clip_low,
                    ratio_clip_high=cfg.effective_ratio_clip_high,
                    ref_log_probs=reference[idx] if reference is not None else None,
                    kl_beta=cfg.kl_beta,
                    kl_estimator=cfg.kl_estimator,
                    entropy=entropy,
                    ent_coef=cfg.ent_coef,
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                metrics["loss"] = loss.item()
                samples += len(idx)
                for key, value in metrics.items():
                    totals[key] += len(idx) * value
            if early_stopped:
                break

        if samples:
            self.update_count += 1
        if (
            samples
            and cfg.ref_update_interval is not None
            and self.ref_policy is not None
            and self.update_count % cfg.ref_update_interval == 0
        ):
            self.sync_ref_policy()
        result = {key: total / max(1, samples) for key, total in totals.items()}
        if early_stopped:
            result["approx_kl"] = approx_kl
        result.update(
            early_stopped=float(early_stopped),
            num_timesteps=float(self.num_timesteps),
            num_episodes=float(self.num_episodes),
            update_count=float(self.update_count),
            mean_episode_score=float(np.mean(info["episode_scores"])),
        )
        return result

    def _learn(
        self, total: int, by_episode: bool, callback: Callback | None
    ) -> GRPOAgent:
        _validate_int("total_episodes" if by_episode else "total_timesteps", total, 0)
        if not total:
            return self
        if self.env is None:
            raise ValueError("load with env to resume training")
        cfg = self.config

        def progress() -> int:
            return self.num_episodes if by_episode else self.num_timesteps

        target = progress() + total
        if cfg.lr_schedule == "linear":
            for group in self.optimizer.param_groups:
                group["lr"] = float(cfg.learning_rate)
        while progress() < target:
            remaining = target - progress()
            episodes = cfg.effective_episodes_per_update
            if by_episode:
                episodes = min(episodes, remaining)
            rollout = self._collect(episodes, None if by_episode else remaining)
            metrics = self._update(rollout)
            if cfg.lr_schedule == "linear":
                fraction = max(0.0, (target - progress()) / total)
                for group in self.optimizer.param_groups:
                    group["lr"] = fraction * float(cfg.learning_rate)
            if metrics is not None:
                metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
                self.training_history.append(metrics.copy())
                if callback is not None and callback(metrics) is False:
                    break
        return self

    def learn(
        self, total_timesteps: int, *, callback: Callback | None = None
    ) -> GRPOAgent:
        """Collect at most total_timesteps additional transitions."""
        return self._learn(total_timesteps, False, callback)

    def learn_episodes(
        self, total_episodes: int, *, callback: Callback | None = None
    ) -> GRPOAgent:
        """Train on exactly total_episodes additional complete episodes unless stopped."""
        return self._learn(total_episodes, True, callback)

    def save(self, path: str | Path) -> None:
        """Save a weights-only checkpoint without pickling the environment."""
        torch.save(
            {
                "config": self.config.to_dict(),
                "obs_space": _space_spec(self.observation_space),
                "action_space": _space_spec(self.action_space),
                "policy": _unwrap(self.policy).state_dict(),
                "ref_policy": (
                    _unwrap(self.ref_policy).state_dict()
                    if self.ref_policy is not None
                    else None
                ),
                "obs_normalizer": (
                    self.obs_normalizer.state_dict()
                    if self.obs_normalizer is not None
                    else None
                ),
                "optimizer": self.optimizer.state_dict(),
                "num_timesteps": self.num_timesteps,
                "num_episodes": self.num_episodes,
                "update_count": self.update_count,
                "training_history": self.training_history,
                "rng_state": self._rng.bit_generator.state,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda"
                    else None
                ),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, env=None, device: str | torch.device = "cpu"
    ) -> GRPOAgent:
        """Restore on the requested device, resolving 'auto' in the loaded config.

        Passing an environment resumes from the next rollout and restores the
        process's PyTorch sampling state. Environment state is not serialized.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        config = GRPOConfig.from_dict({**payload["config"], "device": str(device)})
        space_env = SimpleNamespace(
            observation_space=_restore_space(payload["obs_space"]),
            action_space=_restore_space(payload["action_space"]),
        )
        # Initializing throwaway weights must not reseed an unrelated training
        # run when this checkpoint is loaded for inference.
        seed = config.seed
        config.seed = None
        with torch.random.fork_rng(devices=[]):
            model = cls(space_env if env is None else env, config=config)
        config.seed = seed
        model.config.device = str(model.device)
        model.env = env
        if not _same_space(
            model.observation_space, space_env.observation_space
        ) or not _same_space(model.action_space, space_env.action_space):
            raise ValueError("environment spaces do not match the checkpoint")
        model.policy.load_state_dict(payload["policy"])
        if payload["ref_policy"] is not None:
            if model.ref_policy is None:
                model.sync_ref_policy()
            model.ref_policy.load_state_dict(payload["ref_policy"])
        if model.obs_normalizer is not None:
            model.obs_normalizer.load_state_dict(payload["obs_normalizer"])
        model.optimizer.load_state_dict(payload["optimizer"])
        model.num_timesteps = payload["num_timesteps"]
        model.num_episodes = payload["num_episodes"]
        model.update_count = payload["update_count"]
        model.training_history = payload.get("training_history", [])
        if "rng_state" in payload:
            model._rng.bit_generator.state = payload["rng_state"]
        elif seed is not None:
            model._rng = np.random.default_rng(seed % (2**64))
        if env is not None and "torch_rng_state" in payload:
            torch.set_rng_state(payload["torch_rng_state"])
            if (
                model.device.type == "cuda"
                and payload.get("cuda_rng_state") is not None
            ):
                torch.cuda.set_rng_state(payload["cuda_rng_state"], model.device)
        return model


def DRL_prediction(model, environment, deterministic: bool = True):
    """Run one episode and return FinRL account/action memories when available."""
    observation = _unpack_reset(environment.reset())
    rewards, actions = [], []
    done = False
    while not done:
        action, _ = model.predict(observation, deterministic=deterministic)
        observation, reward, done, _ = _unpack_step(environment.step(action))
        rewards.append(float(reward))
        actions.append(action)
    if hasattr(environment, "save_asset_memory") and hasattr(
        environment, "save_action_memory"
    ):
        return environment.save_asset_memory(), environment.save_action_memory()
    return rewards, actions


class GRPOAgentWrapper:
    """FinRL model factory and training/prediction entry points."""

    def __init__(self, env):
        self.env = env

    def get_model(
        self, model_kwargs=None, config=None, seed=None, device="auto"
    ) -> GRPOAgent:
        """Build an actor from a config or keyword settings with optional overrides."""
        if config is not None and model_kwargs:
            raise ValueError("pass either config or model_kwargs")
        settings = config.to_dict() if config is not None else dict(model_kwargs or {})
        if seed is not None:
            settings["seed"] = seed
        if device != "auto":
            settings["device"] = device
        return GRPOAgent(self.env, **settings)

    @staticmethod
    def train_model(model, total_timesteps=5000, *, callback=None) -> GRPOAgent:
        """Train a GRPO agent for an additional transition budget."""
        return model.learn(total_timesteps, callback=callback)

    DRL_prediction = staticmethod(DRL_prediction)
