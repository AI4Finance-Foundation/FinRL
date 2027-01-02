"""Group-relative outcome and reward-to-go advantages for episodic rollouts."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any
from typing import Literal

import numpy as np


def _validate_int(name: str, value: int, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _validate_bool(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")


def _validate_float(name: str, value: float, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_advantages(
    group_size, gamma, mode, score_mode, adv_clip, eps, sharpe_eps
) -> None:
    _validate_int("group_size", group_size, 1)
    _validate_float("gamma", gamma)
    _validate_float("eps", eps)
    _validate_float("sharpe_eps", sharpe_eps, positive=True)
    if adv_clip is not None:
        _validate_float("adv_clip", adv_clip, positive=True)
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if eps < 0:
        raise ValueError("eps must be non-negative")
    if mode not in ("episode", "rtg"):
        raise ValueError("advantage mode must be 'episode' or 'rtg'")
    if score_mode not in ("return", "sharpe"):
        raise ValueError("score_mode must be 'return' or 'sharpe'")
    if mode == "rtg" and score_mode == "sharpe":
        raise ValueError("Sharpe scoring requires episode mode")


def _rescale(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Keep deviations and their squares in range for extreme financial inputs."""
    scale = float(np.max(np.abs(values)))
    if scale > 1e150 or 0 < scale < 1e-150:
        with np.errstate(under="ignore"):
            return values / scale, scale
    return values, 1.0


def _relative(values: np.ndarray, normalize: bool, eps: float) -> np.ndarray:
    # Even the mean of identical floating-point values can round differently.
    if np.all(values == values[0]):
        return np.zeros_like(values)
    values, scale = _rescale(values)
    # Center differences to preserve small spreads around a large baseline.
    centered = values - values[0]
    centered -= centered.mean()
    if not normalize:
        # Saturate at the output dtype's limits below.
        with np.errstate(over="ignore", under="ignore"):
            return centered * scale
    with np.errstate(under="ignore"):
        std = np.sqrt(np.mean(centered**2))
        if std == 0:
            return np.zeros_like(values)
        return centered / (std + float(eps) / scale)


def _sharpe(steps: np.ndarray, eps: float) -> float:
    if np.all(steps == steps[0]):
        return float(steps[0]) / float(eps)
    steps, scale = _rescale(steps)
    differences = steps - steps[0]
    mean = steps[0] + differences.mean()
    return float(mean) / (float(differences.std(ddof=1)) + float(eps) / scale)


def _flags(name: str, values, shape: tuple[int, ...]) -> np.ndarray:
    flags = np.asarray(values)
    if flags.shape != shape or not np.all((flags == 0) | (flags == 1)):
        raise ValueError(f"{name} must match rewards and contain only 0 or 1")
    return flags.astype(bool)


def compute_group_relative_advantages(
    rewards: np.ndarray,
    dones: np.ndarray,
    *,
    group_size: int = 8,
    gamma: float = 0.99,
    mode: Literal["episode", "rtg"] = "episode",
    score_mode: Literal["return", "sharpe"] = "return",
    std_normalize: bool = True,
    mask_incomplete_episodes: bool = True,
    segment_ends: np.ndarray | None = None,
    adv_clip: float | None = None,
    eps: float = 1e-8,
    sharpe_eps: float = 1e-8,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Group consecutive episodes independently in each column of a (T, N) rollout.

    Episode mode weights each outcome once (DeepSeekMath, arXiv:2402.03300).
    Disable std_normalize for centering alone (Dr. GRPO, arXiv:2503.20783).
    RTG mode weights each step once and records the initial discounted return
    of each episode in episode_scores.
    Scores are listed in column order. A final partial group is always retained.
    Optional segment_ends mark additional cuts between packed partial trajectories.
    Only environment terminations and truncations belong in dones.
    """
    _validate_advantages(group_size, gamma, mode, score_mode, adv_clip, eps, sharpe_eps)
    _validate_bool("std_normalize", std_normalize)
    _validate_bool("mask_incomplete_episodes", mask_incomplete_episodes)
    _validate_bool("return_info", return_info)
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim not in (1, 2):
        raise ValueError("rewards and dones must have matching (T,) or (T, N) shapes")
    if not np.isfinite(rewards).all():
        raise ValueError("rewards must be finite")

    shape = rewards.shape
    dones = _flags("dones", dones, shape)
    boundaries = dones.copy()
    if segment_ends is not None:
        boundaries |= _flags("segment_ends", segment_ends, shape)
    if len(rewards):
        boundaries[-1] = True
    if rewards.ndim == 1:
        rewards, dones = rewards[:, None], dones[:, None]
        boundaries = boundaries[:, None]
    gamma = float(gamma)
    out = np.zeros_like(rewards)
    valid = np.zeros_like(dones)
    scores: list[float] = []
    groups = 0
    for col in range(rewards.shape[1]):
        segments = []
        start = 0
        for end in (np.flatnonzero(boundaries[:, col]) + 1).tolist():
            if dones[end - 1, col] or not mask_incomplete_episodes:
                segments.append((start, end))
            start = end
        for offset in range(0, len(segments), group_size):
            groups += 1
            group = segments[offset : offset + group_size]
            for start, end in group:
                valid[start:end, col] = True
                steps = rewards[start:end, col]
                if score_mode == "sharpe":
                    score = _sharpe(steps, sharpe_eps)
                else:
                    # The backward recurrence also avoids underflow in gamma**t.
                    score = 0.0
                    for t in reversed(range(start, end)):
                        score = float(rewards[t, col]) + gamma * score
                        if mode == "rtg":
                            out[t, col] = score
                if not math.isfinite(score):
                    raise ValueError("episode score exceeds float64 range")
                scores.append(float(score))

            if mode == "episode":
                values = _relative(
                    np.asarray(scores[-len(group) :]), std_normalize, eps
                )
                for (start, end), value in zip(group, values):
                    out[start:end, col] = value
            else:
                region = slice(group[0][0], group[-1][1])
                pool, keep = out[region, col], valid[region, col]
                pool[keep] = _relative(pool[keep], std_normalize, eps)

    # Centered (unscaled) financial returns may exceed float32's range.
    limit = np.finfo(np.float32).max
    if adv_clip is not None:
        limit = min(float(limit), adv_clip)
    with np.errstate(under="ignore"):
        advantages = out.clip(-limit, limit).astype(np.float32).reshape(shape)
    if not return_info:
        return advantages
    return advantages, {
        "valid_mask": valid.reshape(shape),
        "num_complete_episodes": int(dones.sum()),
        "num_episodes_used": len(scores),
        "num_groups": groups,
        "episode_scores": scores,
    }
