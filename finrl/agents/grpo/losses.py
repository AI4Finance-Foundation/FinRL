"""Clipped GRPO policy objective and sample-based KL estimators."""

from __future__ import annotations

import math

import torch

from finrl.agents.grpo.advantages import _validate_float


def _half_grad_cap(estimator: str, *inputs: torch.Tensor) -> float | None:
    # A gradient computed in float32 must still fit when cast back to a half leaf.
    if any(x.dtype == torch.float16 for x in inputs):
        return {"k3": 11.0, "k2": 60000.0}.get(estimator)
    return None


def _validate_loss_options(
    clip_range,
    clip_range_high,
    ratio_clip_low,
    ratio_clip_high,
    kl_beta,
    ent_coef,
    kl_estimator,
) -> tuple[float, float]:
    _validate_float("clip_range", clip_range, positive=True)
    if clip_range >= 1:
        raise ValueError("clip_range must be in (0, 1)")
    for name, value in (
        ("clip_range_high", clip_range_high),
        ("ratio_clip_low", ratio_clip_low),
        ("ratio_clip_high", ratio_clip_high),
    ):
        if value is not None:
            _validate_float(name, value, positive=True)
    for name, value in (("kl_beta", kl_beta), ("ent_coef", ent_coef)):
        _validate_float(name, value)
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if kl_estimator not in ("k3", "k2", "k1"):
        raise ValueError("invalid kl_estimator")
    low = 1.0 - float(clip_range) if ratio_clip_low is None else float(ratio_clip_low)
    width = clip_range if clip_range_high is None else clip_range_high
    high = 1.0 + float(width) if ratio_clip_high is None else float(ratio_clip_high)
    if not 0 < low <= 1 <= high or low >= high:
        raise ValueError("ratio clip bounds must span 1 with low < high")
    return low, high


def compute_kl_penalty(
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    *,
    estimator: str = "k3",
    max_delta: float | None = None,
) -> torch.Tensor:
    """Estimate KL(policy || reference) per action with Schulman's k3, k2 or k1.

    For delta = log(reference / policy), k3 is expm1(delta) - delta.
    Clamp extreme log ratios before exponentiating, including with a custom cap.
    """
    if log_probs.shape != ref_log_probs.shape:
        raise ValueError("log_probs and ref_log_probs must have the same shape")
    if estimator not in ("k3", "k2", "k1"):
        raise ValueError("estimator must be 'k3', 'k2' or 'k1'")
    if max_delta is not None:
        _validate_float("max_delta", max_delta)
        if max_delta < 0:
            raise ValueError("max_delta must be non-negative")

    dtype = torch.promote_types(log_probs.dtype, ref_log_probs.dtype)
    work = torch.float64 if dtype == torch.float64 else torch.float32
    delta = ref_log_probs.to(work) - log_probs.to(work)
    half = dtype == torch.float16
    grad_cap = _half_grad_cap(estimator, log_probs, ref_log_probs)
    if estimator == "k3":
        # Keep both exp(delta) and its square in Adam's working range.
        if max_delta is None:
            max_delta = 10.0 if half else (40.0 if dtype == torch.float64 else 20.0)
        else:
            max_delta = min(float(max_delta), math.log(torch.finfo(work).max) / 2)
        if half or grad_cap is not None:
            max_delta = min(max_delta, 11.0)
        delta = delta.clamp(min=-60000.0 if half else None, max=max_delta)
        kl = (torch.expm1(delta) - delta).clamp_min(0.0)
    else:
        limit = torch.finfo(work).max
        if half:
            limit = 250.0 if estimator == "k2" else 60000.0
        elif estimator == "k2":
            limit = grad_cap or math.sqrt(limit)
        if max_delta is not None:
            limit = min(limit, float(max_delta))
        delta = delta.clamp(-limit, limit)
        kl = 0.5 * delta.square() if estimator == "k2" else -delta
    return kl.to(dtype) if dtype.is_floating_point else kl


def compute_grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_range: float = 0.2,
    clip_range_high: float | None = None,
    ratio_clip_low: float | None = None,
    ratio_clip_high: float | None = None,
    ref_log_probs: torch.Tensor | None = None,
    kl_beta: float = 0.0,
    kl_estimator: str = "k3",
    entropy: torch.Tensor | None = None,
    ent_coef: float = 0.0,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Minimize the DeepSeekMath GRPO surrogate (arXiv:2402.03300) with entropy.

    Explicit ratio bounds override the corresponding clip widths. The
    reported KL loss and entropy are means before applying coefficients.
    Empty or fully masked batches yield a differentiable zero.
    """
    low, high = _validate_loss_options(
        clip_range,
        clip_range_high,
        ratio_clip_low,
        ratio_clip_high,
        kl_beta,
        ent_coef,
        kl_estimator,
    )
    for value in (old_log_probs, advantages, ref_log_probs, entropy, mask):
        if value is not None and value.shape != new_log_probs.shape:
            raise ValueError("all loss inputs must have matching shapes")
    if kl_beta and ref_log_probs is None:
        raise ValueError("kl_beta requires ref_log_probs")
    if ent_coef and entropy is None:
        raise ValueError("ent_coef requires entropy")

    work = torch.float32
    for value in (new_log_probs, old_log_probs, advantages, ref_log_probs, entropy):
        if value is not None:
            work = torch.promote_types(work, value.dtype)
    if mask is not None:
        # Exclude padding before forming ratios. Multiplying a NaN by a
        # zero weight would still contaminate the loss and its gradients.
        weights = mask.to(device=new_log_probs.device, dtype=work)
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("mask weights must be finite and non-negative")
        keep = weights > 0
        weights = weights[keep]
        new_log_probs = new_log_probs[keep]
        old_log_probs = old_log_probs[keep]
        advantages = advantages[keep]
        if ref_log_probs is not None:
            ref_log_probs = ref_log_probs[keep]
        if entropy is not None:
            entropy = entropy[keep]
        if weights.numel():
            weights = weights / weights.max()
            weights = weights / weights.sum()

    def average(values: torch.Tensor) -> torch.Tensor:
        if values.numel() == 0:
            return values.sum()
        if mask is None:
            return values.mean()
        return (values * weights).sum()

    new, old = new_log_probs.to(work), old_log_probs.to(work)
    advantages = advantages.to(work)
    limit = 10.0 if new_log_probs.dtype == torch.float16 else 20.0
    ratio = (new - old).clamp(-limit, limit).exp()
    surrogate = torch.minimum(ratio * advantages, ratio.clamp(low, high) * advantages)
    policy_loss = -average(surrogate)
    kl_loss = new.new_zeros(())
    if kl_beta:
        kl_loss = average(
            compute_kl_penalty(
                new,
                ref_log_probs.to(work),
                estimator=kl_estimator,
                max_delta=_half_grad_cap(kl_estimator, new_log_probs, ref_log_probs),
            )
        )
    bonus = average(entropy.to(work)) if entropy is not None else new.new_zeros(())
    loss = policy_loss + float(kl_beta) * kl_loss - float(ent_coef) * bonus
    with torch.no_grad():
        approx_kl = average(compute_kl_penalty(new, old))
        clipped = average(((ratio < low) | (ratio > high)).to(work))
    return loss, {
        "policy_loss": policy_loss.item(),
        "kl_loss": kl_loss.item(),
        "entropy": bonus.item(),
        "approx_kl": approx_kl.item(),
        "clip_fraction": clipped.item(),
    }
