"""CPU regressions for GRPO math, on-policy training and the FinRL interface."""

from __future__ import annotations

import math
from contextlib import closing
from inspect import signature
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from finrl.agents.grpo import CategoricalPolicy
from finrl.agents.grpo import compute_grpo_loss
from finrl.agents.grpo import compute_group_relative_advantages
from finrl.agents.grpo import compute_kl_penalty
from finrl.agents.grpo import DRL_prediction
from finrl.agents.grpo import GaussianPolicy
from finrl.agents.grpo import GRPOAgent
from finrl.agents.grpo import GRPOAgentWrapper
from finrl.agents.grpo import GRPOConfig
from finrl.agents.grpo import RunningObsNormalizer
from finrl.agents.grpo.networks import _eval_mode
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield
    torch.set_num_threads(previous)


# --------------------------------------------------------------- advantages


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.float32, np.float64])
@pytest.mark.parametrize("flags", [bool, int])
@pytest.mark.parametrize("mode", ["episode", "rtg"])
def test_zero_discount_is_immediate_reward(dtype, flags, mode):
    rewards = np.array([2, 30, -4, 8], dtype=dtype)
    adv, info = compute_group_relative_advantages(
        rewards,
        np.array([0, 1, 0, 1], dtype=flags),
        mode=mode,
        gamma=0.0,
        std_normalize=False,
        return_info=True,
    )
    assert info["episode_scores"] == [2, -4]
    expected = rewards if mode == "rtg" else np.array([2, 2, -4, -4])
    np.testing.assert_array_equal(adv, expected - expected.mean())


@pytest.mark.parametrize("gamma", [0.99, 0.5])
@pytest.mark.parametrize("mode", ["episode", "rtg"])
def test_long_discounted_episode_no_underflow(gamma, mode):
    dones = np.zeros(5000, dtype=bool)
    dones[-1] = True
    with np.errstate(all="raise"):
        adv, info = compute_group_relative_advantages(
            np.ones(5000), dones, mode=mode, gamma=gamma, return_info=True
        )
    assert info["episode_scores"] == pytest.approx([1 / (1 - gamma)])
    assert np.isfinite(adv).all()
    if mode == "rtg":
        assert adv[0] > adv[-1]
    else:
        np.testing.assert_array_equal(adv, 0)


def test_sharpe_offsets_and_signed_returns():
    rewards = [1e9 + 1, 1e9 + 3, -1, -3, 1, 3, 0, 0, -1e200, 1e200]
    with np.errstate(all="raise"):
        adv, info = compute_group_relative_advantages(
            rewards, [0, 1] * 5, score_mode="sharpe", return_info=True
        )
    expected = np.array([1e9 + 2, -2, 2, 0, 0]) / (math.sqrt(2) + 1e-8)
    np.testing.assert_allclose(info["episode_scores"], expected, rtol=1e-14)
    assert np.isfinite(adv).all()


def test_centering_retains_small_spreads_and_rejects_score_overflow():
    adv = compute_group_relative_advantages([1e16, 1e16 + 2], [1, 1], eps=0)
    np.testing.assert_array_equal(adv, [-1, 1])
    with pytest.raises(ValueError, match="score"):
        compute_group_relative_advantages([1e308, 1e308], [0, 1])


@pytest.mark.parametrize("gamma, scores", [(1.0, [3, 4, 9]), (0.9, [2.8, 4, 8.5])])
@pytest.mark.parametrize("normalize", [True, False])
def test_episode_weights_outcomes_equally(gamma, scores, normalize):
    adv, info = compute_group_relative_advantages(
        [1, 2, 4, 4, 5],
        [0, 1, 1, 0, 1],
        gamma=gamma,
        std_normalize=normalize,
        return_info=True,
    )
    centered = scores - np.mean(scores)
    expected = centered / (np.std(scores) + 1e-8) if normalize else centered
    np.testing.assert_allclose(adv, np.repeat(expected, [2, 1, 2]))
    assert adv.dtype == np.float32
    assert info["episode_scores"] == pytest.approx(scores)
    assert info["num_groups"] == 1
    assert info["num_complete_episodes"] == info["num_episodes_used"] == 3


@pytest.mark.parametrize("normalize", [True, False])
def test_rtg_resets_recursion_and_pools_only_within_group(normalize):
    adv, info = compute_group_relative_advantages(
        [1, 2, 4, 20, 8, 4],
        [0, 0, 1, 1, 0, 1],
        gamma=0.5,
        group_size=2,
        mode="rtg",
        std_normalize=normalize,
        eps=0,
        return_info=True,
    )
    # RTGs [3, 4, 4], [20] and [10, 4]. The last episode forms its own pool.
    first = np.array([-4.75, -3.75, -3.75, 12.25])
    second = np.array([3.0, -3.0])
    if normalize:
        first /= np.sqrt((4.75**2 + 2 * 3.75**2 + 12.25**2) / 4)
        second /= 3
    np.testing.assert_allclose(adv, np.r_[first, second])
    assert info["episode_scores"] == [3, 20, 10]
    assert info["num_groups"] == 2


def test_sharpe_sample_std_zero_and_single_step():
    adv, info = compute_group_relative_advantages(
        [1, 3, 0, 4, 0, 0, -1],
        [0, 1, 0, 1, 0, 1, 1],
        score_mode="sharpe",
        sharpe_eps=0.5,
        std_normalize=False,
        return_info=True,
    )
    scores = [2 / (math.sqrt(2) + 0.5), 2 / (math.sqrt(8) + 0.5), 0, -2]
    assert info["episode_scores"] == pytest.approx(scores)
    np.testing.assert_allclose(adv, np.repeat(scores - np.mean(scores), [2, 2, 2, 1]))
    assert adv[0] > adv[2]


@pytest.mark.parametrize("mode", ["episode", "rtg"])
def test_zero_variance_and_zero_epsilon(mode):
    adv = compute_group_relative_advantages([0.1] * 3, [1] * 3, mode=mode, eps=0)
    np.testing.assert_array_equal(adv, 0)


@pytest.mark.parametrize("magnitude", [1e-200, 1e200])
def test_extreme_group_variance(magnitude):
    adv = compute_group_relative_advantages([-magnitude, magnitude], [1, 1], eps=0)
    np.testing.assert_array_equal(adv, [-1, 1])


@pytest.mark.parametrize("size, tail", [(10, [-1, 1]), (5, [0])])
def test_partial_groups_and_clipping(size, tail):
    adv, info = compute_group_relative_advantages(
        np.arange(size),
        np.ones(size),
        group_size=4,
        return_info=True,
        eps=0,
    )
    expected = np.tile(np.array([-3, -1, 1, 3]) / np.sqrt(5), size // 4)
    np.testing.assert_allclose(adv, np.r_[expected, tail])
    assert info["num_groups"] == math.ceil(size / 4)
    clipped = compute_group_relative_advantages(
        np.arange(size), np.ones(size), group_size=4, adv_clip=0.5
    )
    np.testing.assert_allclose(clipped, adv.clip(-0.5, 0.5))


@pytest.mark.parametrize("mask", [True, False])
def test_independent_columns_and_incomplete_episodes(mask):
    adv, info = compute_group_relative_advantages(
        [[1, 10], [1, 30], [4, 30], [100, 30]],
        [[0, 1], [1, 0], [1, 0], [0, 1]],
        gamma=1,
        std_normalize=False,
        mask_incomplete_episodes=mask,
        return_info=True,
    )
    first = (
        [-1, -1, 1, 0]
        if mask
        else [2 - 106 / 3, 2 - 106 / 3, 4 - 106 / 3, 100 - 106 / 3]
    )
    np.testing.assert_allclose(adv[:, 0], first)
    np.testing.assert_allclose(adv[:, 1], [-40, 40, 40, 40])
    assert info["valid_mask"].dtype == np.bool_
    np.testing.assert_array_equal(
        info["valid_mask"], [[1, 1], [1, 1], [1, 1], [not mask, 1]]
    )
    assert info["num_episodes_used"] == 5 - int(mask)
    assert info["num_complete_episodes"] == 4
    assert info["num_groups"] == 2


@pytest.mark.parametrize("shape", [(0,), (0, 2), (5, 0)])
def test_empty_rollout(shape):
    adv, info = compute_group_relative_advantages(
        np.empty(shape), np.empty(shape), return_info=True
    )
    assert adv.shape == info["valid_mask"].shape == shape
    assert adv.dtype == np.float32
    assert (
        info["num_episodes_used"]
        == info["num_complete_episodes"]
        == info["num_groups"]
        == 0
    )
    assert info["episode_scores"] == []


@pytest.mark.parametrize(
    "rewards, dones",
    [
        ([np.nan], [1]),
        ([np.inf], [0]),
        ([-np.inf], [1]),
        ([1], [[1]]),
        (1, 1),
        ([[[1]]], [[[1]]]),
        ([1, 2], [0]),
        ([1], [np.nan]),
        ([1], [-1]),
        ([1], [2]),
    ],
)
def test_invalid_rollouts(rewards, dones):
    with pytest.raises(ValueError):
        compute_group_relative_advantages(rewards, dones)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"group_size": 0},
        {"group_size": 1.5},
        {"eps": -1},
        {"sharpe_eps": 0},
        {"adv_clip": 0},
        {"mode": "other"},
        {"mode": "rtg", "score_mode": "sharpe"},
        {"score_mode": "other"},
        {"std_normalize": "False"},
        {"mask_incomplete_episodes": 1},
        {"return_info": 1},
        {"segment_ends": [1]},
        *[{k: True} for k in ("gamma", "eps", "sharpe_eps", "group_size", "adv_clip")],
    ],
)
def test_invalid_advantage_options(kwargs):
    with pytest.raises(ValueError):
        compute_group_relative_advantages([], [], **kwargs)


# ----------------------------------------------------------- KL and surrogate


def test_kl_estimators_and_signed_derivative():
    logp = torch.tensor([-2.0, -1.0, 0.0], dtype=torch.float64, requires_grad=True)
    ref = torch.full_like(logp, -1.0)
    delta = np.array([1.0, 0.0, -1.0])
    for name, expected in [
        ("k1", -delta),
        ("k2", delta**2 / 2),
        ("k3", np.expm1(delta) - delta),
    ]:
        kl = compute_kl_penalty(logp, ref, estimator=name)
        np.testing.assert_allclose(kl.detach(), expected, atol=1e-15)
    kl.sum().backward()
    np.testing.assert_allclose(logp.grad, -np.expm1(delta))
    assert logp.grad[0] < 0 == logp.grad[1] < logp.grad[2]


def test_kl_near_zero_random_extreme_and_mixed_dtype():
    delta = torch.cat([torch.randn(2000) * 100, torch.linspace(-1e-5, 1e-5, 101)])
    kl = compute_kl_penalty(torch.zeros_like(delta).half(), delta)
    assert kl.dtype == torch.float32
    assert torch.isfinite(kl).all() and (kl >= 0).all()
    assert kl[-1] > 0
    capped = compute_kl_penalty(torch.zeros(1), torch.ones(1) * 10, max_delta=1.0)
    assert capped.item() == pytest.approx(math.e - 2)
    with pytest.raises(ValueError):
        compute_kl_penalty(delta, delta[:, None])
    with pytest.raises(ValueError):
        compute_kl_penalty(delta, delta, estimator="unknown")


DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
def test_extreme_kl_forward_backward(dtype, estimator):
    logp = torch.tensor(
        [-500.0, 500.0, 65000.0, -65000.0, 0.0], dtype=dtype, requires_grad=True
    )
    ref = torch.zeros_like(logp, requires_grad=True)
    kl = compute_kl_penalty(logp, ref, estimator=estimator)
    assert kl.dtype == dtype and torch.isfinite(kl).all()
    if estimator == "k3":
        limit = {torch.float16: 10, torch.float64: 40}.get(dtype, 20)
        assert kl[0].item() == pytest.approx(math.expm1(limit) - limit, rel=5e-3)
        assert (kl >= 0).all()
    kl.sum().backward()
    assert torch.isfinite(logp.grad).all()
    assert torch.isfinite(ref.grad).all()
    opposite = -logp.detach()
    capped = compute_kl_penalty(logp, opposite, estimator=estimator, max_delta=1e6)
    assert torch.isfinite(capped).all()
    assert torch.isfinite(torch.autograd.grad(capped.sum(), logp)[0]).all()


@pytest.mark.parametrize("value", [True, False, -1, np.nan, np.inf, "1"])
def test_invalid_kl_cap(value):
    with pytest.raises(ValueError, match="max_delta"):
        compute_kl_penalty(torch.zeros(1), torch.ones(1), max_delta=value)


@pytest.mark.parametrize(
    "field",
    [
        "clip_range",
        "clip_range_high",
        "ratio_clip_low",
        "ratio_clip_high",
        "kl_beta",
        "ent_coef",
    ],
)
@pytest.mark.parametrize("value", [True, False, np.nan, np.inf, -np.inf, -0.1])
def test_loss_rejects_bad_numbers_even_with_overrides(field, value):
    x = torch.ones(2)
    kw = dict(ratio_clip_low=0.8, ratio_clip_high=1.2, entropy=x, ref_log_probs=x)
    kw[field] = value
    with pytest.raises(ValueError, match=field):
        compute_grpo_loss(x, x, x, **kw)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ent_coef": 1},
        {"kl_beta": 1},
        {"kl_estimator": "other"},
        {"mask": torch.tensor([1, -1])},
        {"mask": torch.tensor([1, np.nan])},
        {"entropy": torch.ones(2, 1)},
        {"ratio_clip_low": 1.1},
    ],
)
def test_invalid_loss_arguments(kwargs):
    x = torch.ones(2)
    with pytest.raises(ValueError):
        compute_grpo_loss(x, x, x, **kwargs)


@pytest.mark.parametrize("masked", [False, True])
def test_empty_loss_has_zero_gradients(masked):
    new = torch.empty(0, 3, requires_grad=True)
    entropy = torch.empty_like(new, requires_grad=True)
    loss, stats = compute_grpo_loss(
        new,
        new.detach(),
        torch.empty_like(new),
        entropy=entropy,
        ent_coef=0.1,
        ref_log_probs=new.detach(),
        kl_beta=0.5,
        mask=torch.ones_like(new) if masked else None,
    )
    assert loss.item() == 0 and not any(stats.values())
    loss.backward()
    for x in (new, entropy):
        assert x.grad is not None and x.grad.shape == x.shape and x.grad.numel() == 0


@pytest.mark.parametrize(
    "wide",
    [None, "new_log_probs", "old_log_probs", "advantages", "entropy", "ref_log_probs"],
)
def test_loss_promotes_all_terms_before_computation(wide):
    inputs = dict(
        new_log_probs=[0, 0],
        old_log_probs=[0.25, 0.5],
        advantages=[1, 3],
        entropy=[0.5, 0.125],
        ref_log_probs=[0.125, 0.25],
    )
    tensors = {
        k: torch.tensor(
            v, dtype=torch.float64 if k == wide else torch.float16, requires_grad=True
        )
        for k, v in inputs.items()
    }
    work = torch.float64 if wide else torch.float32
    loss, stats = compute_grpo_loss(**tensors, ent_coef=0.1, kl_beta=0.1)
    expected, metrics = compute_grpo_loss(
        **{k: v.to(work) for k, v in tensors.items()}, ent_coef=0.1, kl_beta=0.1
    )
    assert loss.dtype == work and stats == metrics
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(torch.isfinite(x.grad).all() for x in tensors.values())


@pytest.mark.parametrize("dtype", DTYPES)
def test_extreme_ratios_do_not_poison_gradients(dtype):
    new = torch.tensor([500.0, -500.0, 500.0, -500.0], dtype=dtype, requires_grad=True)
    old = torch.zeros_like(new)
    loss, stats = compute_grpo_loss(
        new, old, torch.tensor([1.0, -1.0, -1.0, 1.0]), ref_log_probs=old, kl_beta=0.1
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(new.grad).all()
    assert all(map(math.isfinite, stats.values()))


@pytest.mark.parametrize("estimator, value", [("k2", -65000.0), ("k3", -12.0)])
def test_promoted_kl_backward_fits_half_leaf(estimator, value):
    new = torch.tensor([value], dtype=torch.float16, requires_grad=True)
    ref = -new.detach().float() if estimator == "k2" else torch.zeros(1)
    penalty = compute_kl_penalty(new, ref, estimator=estimator)
    assert torch.isfinite(torch.autograd.grad(penalty.sum(), new)[0]).all()
    loss, _ = compute_grpo_loss(
        new,
        new.detach(),
        torch.ones(1),
        ref_log_probs=ref,
        kl_estimator=estimator,
        kl_beta=1,
    )
    loss.backward()
    assert torch.isfinite(new.grad).all()


def test_mask_weights_normalize_without_overflow():
    new = torch.zeros(2, requires_grad=True)
    loss, _ = compute_grpo_loss(
        new, new.detach(), torch.ones(2), mask=torch.full((2,), 3e38)
    )
    assert loss.item() == -1
    loss.backward()
    torch.testing.assert_close(new.grad, torch.full((2,), -0.5))


@pytest.mark.parametrize(
    "options, low, high",
    [
        ({}, 0.8, 1.2),
        ({"clip_range_high": 0.4}, 0.8, 1.4),
        (
            {"ratio_clip_low": 0.9, "ratio_clip_high": 1.3, "clip_range_high": 0.8},
            0.9,
            1.3,
        ),
    ],
)
def test_surrogate_clipping_both_signs_and_regularizers(options, low, high):
    ratio = torch.tensor([2.0, 0.5, 2.0, 0.5])
    new = ratio.log()
    old = torch.zeros_like(new)
    adv = torch.tensor([1.0, -1.0, -1.0, 1.0])
    loss, metrics = compute_grpo_loss(
        new,
        old,
        adv,
        entropy=torch.arange(4.0),
        ent_coef=0.5,
        ref_log_probs=new + 1,
        kl_beta=0.1,
        **options,
    )
    policy = -(high - low - 2 + 0.5) / 4
    assert metrics == pytest.approx(
        dict(
            policy_loss=policy,
            kl_loss=math.e - 2,
            entropy=1.5,
            approx_kl=0.25,
            clip_fraction=1.0,
        )
    )
    assert all(type(value) is float for value in metrics.values())
    assert loss.item() == pytest.approx(policy + 0.1 * (math.e - 2) - 0.75, abs=1e-6)


@pytest.mark.parametrize(
    "weights, expected", [([True, False], -1), ([0.2, 0.3], -2.2), ([False, False], 0)]
)
def test_masked_loss(weights, expected):
    new = torch.zeros(2, requires_grad=True)
    loss, stats = compute_grpo_loss(
        new, torch.zeros(2), torch.tensor([1.0, 3.0]), mask=torch.tensor(weights)
    )
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    if expected == 0:
        assert not any(stats.values())
        assert torch.equal(new.grad, torch.zeros(2))


def test_padded_samples_are_excluded_before_ratio_and_kl():
    new = torch.tensor([0.0, math.nan], requires_grad=True)
    values = torch.tensor([1.0, math.nan])
    loss, stats = compute_grpo_loss(
        new,
        torch.zeros(2),
        values,
        mask=torch.tensor([True, False]),
        ref_log_probs=values,
        kl_beta=0.1,
        entropy=values,
        ent_coef=0.2,
    )
    assert loss.item() == pytest.approx(-1.2 + 0.1 * (math.e - 2))
    assert all(map(math.isfinite, stats.values()))
    loss.backward()
    assert new.grad[1] == 0 and torch.isfinite(new.grad).all()


# --------------------------------------------------------------- networks


@pytest.mark.parametrize("policy", [GaussianPolicy, CategoricalPolicy])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"obs_dim": 0},
        {"action_dim": -1},
        {"action_dim": True},
        {"hidden_sizes": ()},
        {"hidden_sizes": (4, 0)},
        {"hidden_sizes": (2.5,)},
        {"activation": "unknown"},
        {"dropout": 1.0},
        {"use_batch_norm": 1},
    ],
)
def test_policy_constructor_validation(policy, kwargs):
    with pytest.raises(ValueError):
        policy(**{"obs_dim": 3, "action_dim": 2, **kwargs})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action_low": [0, 2], "action_high": 1},
        {"action_high": np.nan},
        {"action_low": np.inf},
        {"action_high": -np.inf},
        {"action_low": [1, 2, 3]},
        {"log_std_min": 0, "log_std_max": 0},
        {"log_std_max": -6},
        {"init_log_std": 3},
        {"log_std_min": -100},
        {"log_std_max": 100},
        {"state_dependent_std": 1},
    ],
)
def test_gaussian_constructor_validation(kwargs):
    with pytest.raises(ValueError):
        GaussianPolicy(3, 2, **kwargs)


@pytest.mark.parametrize("args", [(0,), (True,), (2, -1), (2, 1, 0), (2, 1, np.inf)])
def test_normalizer_constructor_validation(args):
    with pytest.raises(ValueError):
        RunningObsNormalizer(*args)


def test_invalid_observations_do_not_corrupt_statistics():
    stats = RunningObsNormalizer(2)
    for values in ([[1], [2]], [1, np.inf], [np.nan, 2]):
        for op in (stats.update, stats.normalize):
            with pytest.raises(ValueError):
                op(values)
    assert stats.count == 0


def test_normalizer_extreme_initial_mean_and_unrepresentable_variance():
    stats = RunningObsNormalizer(1)
    stats.update([[1e200]])
    assert stats.var.item() == stats.normalize([1e200]).item() == 0
    with pytest.raises(ValueError, match="variance"):
        stats.update([[-1e200]])
    assert stats.count.item() == 1 and stats.mean.item() == 1e200


@pytest.mark.parametrize(
    "low, high",
    [(-1.0, 1.0), (-2.0, 2.0), (0.2, 1.5), (-np.inf, np.inf), (0.0, np.inf)],
)
@pytest.mark.parametrize("dependent", [False, True])
def test_gaussian_raw_log_prob_and_bounds(low, high, dependent):
    policy = GaussianPolicy(
        3, 2, low, high, (16,), state_dependent_std=dependent, init_log_std=1.0
    )
    obs = torch.randn(64, 3)
    env, raw, logp = policy.act(obs)
    assert ((env >= low) & (env <= high)).all()
    torch.testing.assert_close(env, raw.clamp(low, high))
    if math.isfinite(low):
        assert (raw != env).any()
    evaluated, entropy = policy.evaluate_actions(obs, raw)
    torch.testing.assert_close(evaluated, logp, atol=1e-6, rtol=0)
    torch.testing.assert_close(logp, policy.distribution(obs).log_prob(raw).sum(-1))
    assert entropy.shape == (64,)
    midpoint = (low + high) / 2 if math.isfinite(low) and math.isfinite(high) else 0.0
    torch.testing.assert_close(policy.mean_head.bias, torch.full((2,), midpoint))
    with torch.no_grad():
        param = policy.log_std_head.bias if dependent else policy.log_std
        param.copy_(torch.tensor([-100.0, 100.0]))
    torch.testing.assert_close(
        policy.distribution(obs).stddev.log(), torch.tensor([-5.0, 2.0]).expand(64, 2)
    )
    assert {"action_low", "action_high", "has_finite_low", "has_finite_high"} <= dict(
        policy.named_buffers()
    ).keys()


@pytest.mark.parametrize("activation", ["tanh", "relu", "gelu", "silu"])
def test_categorical_and_orthogonal_initialization(activation):
    policy = CategoricalPolicy(3, 4, (8,), activation)
    obs = torch.randn(10, 3)
    dist = policy.distribution(obs)
    for deterministic in (True, False):
        actions, raw, logp = policy.act(obs, deterministic)
        assert torch.equal(raw, actions)
        if deterministic:
            assert torch.equal(actions, dist.probs.argmax(-1))
        evaluated, entropy = policy.evaluate_actions(obs, raw)
        torch.testing.assert_close(dist.log_prob(actions), logp)
        torch.testing.assert_close(logp, evaluated)
        torch.testing.assert_close(entropy, dist.entropy())
    hidden = policy.trunk[0].weight
    head = policy.logits_head.weight
    torch.testing.assert_close(hidden.T @ hidden, 2 * torch.eye(3))
    torch.testing.assert_close(head @ head.T, 1e-4 * torch.eye(4), atol=1e-9, rtol=1e-5)


def test_eval_mode_preserves_shared_submodules_even_on_exception():
    shared = nn.Dropout(0.9)
    bn = nn.BatchNorm1d(4)
    net = nn.Sequential(nn.Sequential(shared, bn), nn.Sequential(shared)).train()
    net[1].eval()
    shared.train()
    bn.eval()
    before = {m: m.training for m in net.modules()}
    with pytest.raises(RuntimeError, match="intentional"):
        with _eval_mode(net):
            assert not any(m.training for m in net.modules())
            with _eval_mode(net[0]):
                shared.train()
            assert not shared.training
            net(torch.ones(1, 4))
            raise RuntimeError("intentional")
    assert before == {m: m.training for m in net.modules()}
    assert shared.training and bn.num_batches_tracked.item() == 0


def test_normalizer_merges_uneven_batches_and_clips():
    stats = RunningObsNormalizer(2, clip_obs=2)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]], dtype=torch.float64)
    stats.update(x[:1])
    stats.update(x[1:])
    assert stats.count == 3
    torch.testing.assert_close(stats.mean, x.mean(0))
    torch.testing.assert_close(stats.var, x.var(0, unbiased=False))
    torch.testing.assert_close(stats.normalize([1e5, -1e5]), torch.tensor([2.0, -2.0]))
    restored = RunningObsNormalizer(2)
    restored.load_state_dict(stats.state_dict())
    torch.testing.assert_close(restored.normalize(x * 10), stats.normalize(x * 10))


# ------------------------------------------------------------ configuration


@pytest.mark.parametrize(
    "field",
    [
        "group_size",
        "episodes_per_update",
        "adv_clip",
        "gamma",
        "learning_rate",
        "clip_range",
        "clip_range_high",
        "ratio_clip_low",
        "ratio_clip_high",
        "kl_beta",
        "ref_update_interval",
        "ent_coef",
        "target_kl",
        "n_epochs",
        "batch_size",
        "max_grad_norm",
        "init_log_std",
        "log_std_min",
        "log_std_max",
        "dropout",
        "obs_clip",
        "eps",
        "sharpe_eps",
        "seed",
    ],
)
@pytest.mark.parametrize("value", [True, False, np.nan, np.inf, -np.inf])
def test_config_numeric_types(field, value):
    with pytest.raises(ValueError):
        GRPOConfig(**{field: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 0},
        {"group_size": 1.5},
        {"episodes_per_update": -1},
        {"adv_clip": 0},
        {"gamma": 1.1},
        {"learning_rate": 0},
        {"lr_schedule": "cosine"},
        {"clip_range": 0},
        {"clip_range": 1},
        {"clip_range_high": 0},
        {"ratio_clip_low": 1.1},
        {"ratio_clip_low": 0},
        {"ratio_clip_high": 0.9},
        {"ratio_clip_low": 1, "ratio_clip_high": 1},
        {"kl_beta": -1},
        {"kl_estimator": "foo"},
        {"ref_update_interval": 0},
        {"ent_coef": -0.1},
        {"target_kl": 0},
        {"n_epochs": 0},
        {"batch_size": 0},
        {"max_grad_norm": 0},
        {"hidden_sizes": ()},
        {"hidden_sizes": (True,)},
        {"hidden_sizes": [32]},
        {"hidden_sizes": (32, 0)},
        {"activation": "bogus"},
        {"init_log_std": 3},
        {"log_std_max": -5},
        {"dropout": 1},
        {"obs_clip": 0},
        {"eps": -1},
        {"sharpe_eps": 0},
        {"advantage_mode": "gae"},
        {"score_mode": "sortino"},
        {"advantage_mode": "rtg", "score_mode": "sharpe"},
        {"normalize_obs": 1},
        {"seed": 1.5},
        {"device": "abc"},
    ],
)
def test_config_invalid_ranges_and_choices(kwargs):
    with pytest.raises(ValueError):
        GRPOConfig(**kwargs)


def test_config_roundtrip_and_effective_bounds():
    cfg = GRPOConfig(clip_range=0.1, clip_range_high=0.35, group_size=5)
    assert cfg.effective_episodes_per_update == 5
    assert cfg.effective_ratio_clip_low == 0.9
    assert cfg.effective_ratio_clip_high == 1.35
    assert GRPOConfig.from_dict(cfg.to_dict()) == cfg
    explicit = GRPOConfig(ratio_clip_low=1, ratio_clip_high=1.1, episodes_per_update=3)
    assert explicit.effective_episodes_per_update == 3
    assert explicit.effective_ratio_clip_low == 1
    assert explicit.effective_ratio_clip_high == 1.1


# -------------------------------------------------------------- agent API


class _ToyEnv(gym.Env):
    """Short deterministic dynamics with action-dependent rewards and truncation."""

    def __init__(self, discrete=True, horizon=3):
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (2, 2), dtype=np.float32)
        self.action_space = (
            gym.spaces.Discrete(3, start=2)
            if discrete
            else gym.spaces.Box(0.2, 1.5, (1, 2), dtype=np.float64)
        )
        self.horizon = horizon
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        self.t = 0
        self.obs = self.np_random.normal(size=(2, 2)).astype(np.float32)
        return self.obs, {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.t += 1
        self.obs += 0.25
        return self.obs, float(np.sum(action)), False, self.t == self.horizon, {}


class _LegacyEnv(_ToyEnv):
    def reset(self):
        return super().reset(seed=3)[0].tolist()

    def step(self, action):
        obs, reward, _, done, info = super().step(action)
        return obs.tolist(), reward, done, info


def _agent(env=None, **kwargs):
    return GRPOAgent(
        env if env is not None else _ToyEnv(),
        device="cpu",
        seed=7,
        hidden_sizes=(16,),
        group_size=4,
        n_epochs=2,
        **kwargs,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dependent", [True, False])
def test_mixed_box_dimensions_raw_likelihood_and_exact_projection(dtype, dependent):
    env = _ToyEnv(False)
    low = np.array([[-1, 0.2, -np.inf], [-np.inf, -5, 0.1]], dtype=dtype)
    high = np.array([[1, 1.5, np.inf], [-0.3, np.inf, 0.1]], dtype=dtype)
    env.action_space = box = gym.spaces.Box(low, high, dtype=dtype)
    model = _agent(env, state_dependent_std=dependent)
    policy = model.policy
    obs = torch.randn(64, 4)
    assert torch.isfinite(policy.mean_head.bias).all()
    for deterministic in (True, False):
        projected, raw, logp = policy.act(obs, deterministic)
        evaluated, _ = policy.evaluate_actions(obs, raw)
        torch.testing.assert_close(logp, evaluated)
        assert torch.isfinite(logp).all()
        actions = model._env_actions(projected.detach(), single=False)
        assert all(box.contains(x) for x in actions)
        expected = np.clip(
            raw.detach().numpy().reshape(actions.shape).astype(dtype), low, high
        )
        np.testing.assert_array_equal(actions, expected)
        assert box.contains(
            model.predict(obs[0].reshape(2, 2).numpy(), deterministic=deterministic)[0]
        )
    model.learn_episodes(4)


@pytest.mark.parametrize("start", [-5, 7])
def test_discrete_offset_and_batch_dtype(start):
    env = _ToyEnv()
    options = (
        {"dtype": np.int32}
        if "dtype" in signature(gym.spaces.Discrete).parameters
        else {}
    )
    env.action_space = gym.spaces.Discrete(3, start=start, **options)
    model = _agent(env)
    rollout = model._collect(4, None)
    np.testing.assert_array_equal(rollout.rewards, rollout.raw_actions.numpy() + start)
    logp, _ = model.policy.evaluate_actions(rollout.observations, rollout.raw_actions)
    torch.testing.assert_close(logp, rollout.old_log_probs)
    actions, _ = model.predict(np.zeros((5, 2, 2)))
    assert actions.dtype == env.action_space.dtype and all(
        env.action_space.contains(a) for a in actions
    )


def test_observation_precision_and_shape_in_collection():
    model = _agent(normalize_obs=True)
    batch = np.array([np.full((2, 2), 1e9 + i) for i in (1, 3)])[:, ::-1]
    obs = model._observations(batch, update=True)
    torch.testing.assert_close(obs, torch.tensor([[-1.0] * 4, [1.0] * 4]))
    with pytest.raises(ValueError, match="observation shape"):
        model._observations(batch.reshape(4, 2), update=True)


@pytest.mark.skipif(
    "dtype" not in signature(gym.spaces.Discrete).parameters,
    reason="Gymnasium requires int64 discrete actions in this version",
)
def test_unsigned_discrete_start_above_int64():
    env = _ToyEnv()
    env.action_space = gym.spaces.Discrete(3, start=2**63 + 5, dtype=np.uint64)
    model = _agent(env)
    actions, _ = model.predict(np.zeros((3, 2, 2)))
    assert actions.dtype == np.uint64
    assert all(env.action_space.contains(x) for x in actions)
    assert env.action_space.contains(model.predict(np.zeros((2, 2)))[0])


def test_invalid_collection_budgets_and_genuine_seed_errors_are_not_hidden():
    model = _agent()
    for episodes, steps in [(0, None), (2, 0), (-1, 1)]:
        with pytest.raises(ValueError):
            model._collect(episodes, steps)
    with patch.object(model.env, "reset", side_effect=TypeError("bad seed")) as reset:
        with pytest.raises(TypeError, match="bad seed"):
            model._collect(1, None)
        reset.assert_called_once()


@pytest.mark.parametrize("discrete", [True, False])
def test_only_actor_parameters_are_trained_and_predict_handles_shapes(discrete):
    env = _ToyEnv(discrete)
    model = _agent(env)
    policy = (
        CategoricalPolicy(4, 3, (16,))
        if discrete
        else GaussianPolicy(4, 2, 0.2, 1.5, (16,))
    )
    params = model.optimizer.param_groups[0]["params"]
    assert set(params) == set(model.policy.parameters())
    count = sum(p.numel() for p in params)
    assert count == sum(p.numel() for p in policy.parameters())
    assert count == (4 + 1) * 16 + (16 + 1) * (3 if discrete else 2) + (
        0 if discrete else 2
    )
    critic_count = (4 + 1) * 16 + (16 + 1)
    assert count / (count + critic_count) < 0.6
    assert not hasattr(model, "critic") and model.ref_policy is None
    obs, _ = env.reset(seed=0)
    action, state = model.predict(obs.tolist())
    assert state is None and env.action_space.contains(action)
    batch, _ = model.predict(np.stack([obs, obs]))
    assert batch.shape == (2, *env.action_space.shape)
    assert batch.dtype == env.action_space.dtype
    np.testing.assert_array_equal(batch[0], action)
    if discrete:
        assert type(action) is int
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, 4)))


def test_space_and_budget_errors():
    env = _ToyEnv()
    with pytest.raises(ValueError):
        GRPOAgent(env, GRPOConfig(), seed=1)
    model = _agent(env)
    for train in (model.learn, model.learn_episodes):
        assert train(0) is model
        for budget in (True, -1, 1.5):
            with pytest.raises(ValueError):
                train(budget)
    env.action_space = gym.spaces.MultiBinary(3)
    with pytest.raises(TypeError, match="action_space"):
        GRPOAgent(env)
    env.observation_space = gym.spaces.Discrete(2)
    with pytest.raises(TypeError, match="observation_space"):
        GRPOAgent(env)


@pytest.mark.parametrize("env_cls", [_ToyEnv, _LegacyEnv])
def test_gym_apis_strict_budget_and_masking(env_cls):
    model = _agent(env_cls())
    assert model.learn(2) is model
    assert model.num_timesteps == 2 and model.update_count == 0
    assert not model.optimizer.state
    model.learn(14)
    assert (model.num_timesteps, model.num_episodes, model.update_count) == (16, 4, 1)
    rewards, actions = DRL_prediction(model, model.env)
    assert len(rewards) == len(actions) == 3
    np.testing.assert_array_equal(rewards, actions)
    unmasked = _agent(env_cls(), mask_incomplete_episodes=False, advantage_mode="rtg")
    unmasked.learn(2)
    assert unmasked.update_count == 1 and unmasked.num_episodes == 0


def _assert_frozen_copy(model):
    assert not model.ref_policy.training
    assert all(
        not p.requires_grad and p.grad is None for p in model.ref_policy.parameters()
    )
    for name, value in model.policy.state_dict().items():
        assert torch.equal(value, model.ref_policy.state_dict()[name])


def test_reference_creation_freezing_and_periodic_sync():
    manual = _agent()
    manual.sync_ref_policy()
    _assert_frozen_copy(manual)
    model = _agent(kl_beta=0.1, ref_update_interval=2)
    _assert_frozen_copy(model)
    original = [p.clone() for p in model.ref_policy.parameters()]
    model.learn_episodes(4)
    assert all(
        torch.equal(a, b) for a, b in zip(original, model.ref_policy.parameters())
    )
    assert any(
        not torch.equal(a, b) for a, b in zip(original, model.policy.parameters())
    )
    model.learn_episodes(4)
    _assert_frozen_copy(model)


def test_target_kl_blocks_violating_minibatch_before_zero_grad():
    model = _agent(
        target_kl=0.01,
        batch_size=2,
        kl_beta=0.1,
        ref_update_interval=1,
        dropout=0.6,
        use_batch_norm=True,
    )
    initial = {k: v.clone() for k, v in model.policy.state_dict().items()}
    evaluate = model.policy.evaluate_actions

    def divergent(obs, actions):
        logp, entropy = evaluate(obs, actions)
        return logp + 2, entropy

    with patch.object(
        model.policy, "evaluate_actions", side_effect=divergent
    ) as calls, patch.object(
        model.optimizer, "zero_grad", wraps=model.optimizer.zero_grad
    ) as zero, patch.object(
        model.optimizer, "step", wraps=model.optimizer.step
    ) as step, patch.object(
        model, "sync_ref_policy"
    ) as sync:
        model.learn_episodes(4)
    assert calls.call_count == 1
    zero.assert_not_called()
    step.assert_not_called()
    sync.assert_not_called()
    assert model.update_count == model.training_history[0]["update_count"] == 0
    torch.testing.assert_close(model.policy.state_dict(), initial, rtol=0, atol=0)
    _assert_frozen_copy(model)
    assert model.training_history[0]["early_stopped"]
    assert model.training_history[0]["approx_kl"] > model.config.target_kl


@pytest.mark.parametrize("by_episode", [True, False])
def test_linear_decay_partial_batch_and_callback(by_episode):
    model = _agent(lr_schedule="linear")
    observed = []
    train = model.learn_episodes if by_episode else model.learn
    train(
        10 if by_episode else 30,
        callback=lambda m: observed.append(model.optimizer.param_groups[0]["lr"]),
    )
    assert observed == pytest.approx([0.6 * 3e-4, 0.2 * 3e-4, 0])
    assert model.num_episodes == 10
    train(20 if by_episode else 60, callback=lambda m: False)
    assert model.num_episodes == 14
    assert model.update_count == len(model.training_history) == 4


def test_batch_norm_dropout_singleton_and_frozen_prediction():
    model = _agent(use_batch_norm=True, dropout=0.6, normalize_obs=True, batch_size=11)
    model.learn_episodes(4)
    bn = next(
        layer for layer in model.policy.modules() if isinstance(layer, nn.BatchNorm1d)
    )
    assert bn.num_batches_tracked == 2
    before = model.obs_normalizer.count.item()
    obs, _ = model.env.reset()
    assert model.predict(obs) == model.predict(obs)
    assert before == model.obs_normalizer.count == 12
    assert model.policy.training and bn.training and bn.num_batches_tracked == 2


class _TraceEnv(gym.Env):
    """Encode worker, episode, time and last action in every observation."""

    def __init__(self, worker):
        self.worker = worker
        self.horizon = 2 + worker
        self.episode = -1
        self.action_space = gym.spaces.Discrete(3, start=4)
        self.observation_space = gym.spaces.Box(0, 100, (4,), dtype=np.float32)
        self.trace = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.obs = np.array([self.worker, self.episode, 0, 0], dtype=np.float32)
        return self.obs, {}

    def step(self, action):
        assert self.action_space.contains(action)
        t = int(self.obs[2])
        assert t < self.horizon
        reward = float(10000 * self.worker + 1000 * self.episode + 10 * t + action)
        done = t + 1 == self.horizon
        self.trace.append((self.obs.copy(), int(action), reward, done))
        self.obs[2:] = [t + 1, action]
        return (
            self.obs,
            reward,
            done and self.worker != 1,
            done and self.worker == 1,
            {},
        )


class _TraceVector(gym.vector.SyncVectorEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        assert not self._autoreset_envs.any()
        return result


@pytest.mark.parametrize("mode", list(getattr(gym.vector, "AutoresetMode", ())))
def test_vector_every_transition_matches_worker_after_reset(mode):
    factories = [lambda i=i: _TraceEnv(i) for i in range(3)]
    with closing(_TraceVector(factories, autoreset_mode=mode, copy=False)) as env:
        model = _agent(env)
        rollout = model._collect(episodes=13, steps=None)
        assert model.num_episodes == rollout.dones.sum() == 13
        assert model.num_timesteps == 36
        # The workers all finish after twelve vector steps. Reconstruct the
        # exact completion order, breaking ties by worker index.
        expected = []
        for end in range(1, 13):
            for worker in env.envs:
                if end % worker.horizon == 0:
                    expected.extend(worker.trace[end - worker.horizon : end])
        for worker in env.envs:
            assert len(worker.trace) == 12
            for step, (obs, _, _, _) in enumerate(worker.trace):
                episode, t = divmod(step, worker.horizon)
                previous = worker.trace[step - 1][1] if t else 0
                np.testing.assert_array_equal(
                    obs, [worker.worker, episode, t, previous]
                )
        obs, actions, rewards, dones = zip(*expected)
        np.testing.assert_array_equal(rollout.observations.numpy(), obs)
        np.testing.assert_array_equal(rollout.raw_actions.numpy() + 4, actions)
        np.testing.assert_array_equal(rollout.rewards, rewards)
        np.testing.assert_array_equal(rollout.dones, dones)
        logp, _ = model.policy.evaluate_actions(
            rollout.observations, rollout.raw_actions
        )
        torch.testing.assert_close(logp, rollout.old_log_probs)


@pytest.mark.parametrize("mode", ["episode", "rtg"])
@pytest.mark.parametrize("mask", [True, False])
def test_vector_partial_tails_are_separate_and_never_count_as_done(mode, mask):
    with closing(
        gym.vector.SyncVectorEnv([lambda i=i: _TraceEnv(i) for i in range(3)])
    ) as env:
        model = _agent(
            env, mask_incomplete_episodes=mask, advantage_mode=mode, gamma=1.0
        )
        rollout = model._collect(episodes=10, steps=11)
        assert model.num_timesteps == 11
        assert model.num_episodes == rollout.dones.sum() == 3
        np.testing.assert_array_equal(np.flatnonzero(rollout.dones), [1, 4, 6])
        np.testing.assert_array_equal(
            np.flatnonzero(rollout.segment_ends), [1, 4, 6, 7, 10]
        )
        segments = np.split(rollout.rewards, [2, 5, 7, 8])
        used = segments[:3] if mask else segments
        scores = [sum(segment) for segment in used]
        adv, info = compute_group_relative_advantages(
            rollout.rewards,
            rollout.dones,
            segment_ends=rollout.segment_ends,
            mask_incomplete_episodes=mask,
            mode=mode,
            gamma=1.0,
            std_normalize=False,
            return_info=True,
        )
        assert info["num_complete_episodes"] == 3
        assert info["num_episodes_used"] == len(used)
        assert info["episode_scores"] == scores
        if mode == "rtg":
            pooled = np.concatenate([s[::-1].cumsum()[::-1] for s in used])
            expected = pooled - pooled.mean()
        else:
            expected = np.repeat(scores - np.mean(scores), [len(s) for s in used])
        np.testing.assert_allclose(adv[: len(expected)], expected)
        np.testing.assert_array_equal(adv[len(expected) :], 0)
        assert model._update(rollout)["mean_episode_score"] == np.mean(scores)


def test_vector_uneven_truncations_and_non_multiple_step_limit():
    with closing(
        gym.vector.SyncVectorEnv(
            [lambda: _ToyEnv(horizon=2), lambda: _ToyEnv(horizon=5)]
        )
    ) as env:
        model = _agent(env, normalize_obs=True)
        model.learn_episodes(4)
        assert model.num_episodes == 4
        assert model.num_timesteps == 11  # 3 two-step episodes, one five-step episode
        model.learn(7)
        assert model.num_timesteps == model.obs_normalizer.count == 18
        assert model.num_episodes == 6


def test_seeded_runs_reproduce_actions_weights_and_reset_sequence():
    def train():
        model = _agent(_ToyEnv(False))
        model.learn(36)
        return model

    a, b = train(), train()
    assert a.env.seeds == b.env.seeds and len(set(a.env.seeds)) == 12
    assert all(
        torch.equal(x, y) for x, y in zip(a.policy.parameters(), b.policy.parameters())
    )
    obs = np.ones((2, 2))
    np.testing.assert_array_equal(a.predict(obs)[0], b.predict(obs)[0])


@pytest.mark.parametrize(
    "discrete, compiled", [(True, False), (False, False), (False, True)]
)
def test_safe_checkpoint_prediction_and_resume(tmp_path, discrete, compiled):
    env = _ToyEnv(discrete)
    model = _agent(env, normalize_obs=True, kl_beta=0.1, state_dependent_std=True)
    model.learn_episodes(8)
    if compiled:
        model.policy = torch.compile(model.policy, backend="eager")
        model.ref_policy = torch.compile(model.ref_policy, backend="eager")
    path = tmp_path / "grpo.pt"
    model.save(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert not any(k.startswith("_orig_mod.") for k in data["policy"])
    obs, _ = env.reset(seed=10)
    rng_before_load = torch.get_rng_state()
    loaded = GRPOAgent.load(path)
    assert torch.equal(torch.get_rng_state(), rng_before_load)
    assert loaded.config == model.config
    assert loaded.observation_space == env.observation_space
    assert loaded.action_space == env.action_space
    assert (loaded.num_timesteps, loaded.num_episodes, loaded.update_count) == (
        24,
        8,
        2,
    )
    np.testing.assert_array_equal(loaded.predict(obs)[0], model.predict(obs)[0])
    assert loaded.training_history == model.training_history
    for layer in ("policy", "ref_policy", "obs_normalizer", "optimizer"):
        torch.testing.assert_close(
            getattr(loaded, layer).state_dict(), data[layer], atol=0, rtol=0
        )
    assert not loaded.ref_policy.training and not any(
        p.requires_grad for p in loaded.ref_policy.parameters()
    )
    with pytest.raises(ValueError, match="env"):
        loaded.learn(10)
    with pytest.raises(ValueError, match="spaces"):
        GRPOAgent.load(path, env=_ToyEnv(not discrete))
    resumed = GRPOAgent.load(path, env=env)
    resumed.learn(12)
    assert resumed.update_count == 3 and resumed.num_timesteps == 36
    assert any(
        not torch.equal(a, b)
        for a, b in zip(loaded.policy.parameters(), resumed.policy.parameters())
    )


@pytest.mark.parametrize("saved, requested", [("auto", "cpu"), ("cpu", "auto")])
def test_checkpoint_device_override_manual_reference_and_strict_spaces(
    tmp_path, saved, requested
):
    env = _ToyEnv(False)
    model = GRPOAgent(env, seed=12, device=saved, gamma=np.float32(0.9))
    model.sync_ref_policy()
    model.learn_episodes(
        4, callback=lambda metrics: metrics.update(extra=np.float32(3))
    )
    assert "extra" not in model.training_history[0]
    path = tmp_path / "manual.pt"
    model.save(path)
    data = torch.load(path, weights_only=True, map_location="cpu")
    assert type(data["config"]["gamma"]) is float
    assert data["config"]["kl_beta"] == 0
    with patch("torch.load", wraps=torch.load) as load:
        restored = GRPOAgent.load(path, device=requested)
        assert load.call_args.kwargs["weights_only"] is True
    expected = "cuda" if requested == "auto" and torch.cuda.is_available() else "cpu"
    assert restored.config.device == str(restored.device) == expected
    assert not restored.ref_policy.training
    assert all(not p.requires_grad for p in restored.ref_policy.parameters())
    torch.testing.assert_close(
        restored.ref_policy.cpu().state_dict(), data["ref_policy"], rtol=0, atol=0
    )
    env.action_space = gym.spaces.Box(0.2, 1.50000001, (1, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="spaces"):
        GRPOAgent.load(path, env=env)


def test_vector_checkpoint_matches_uninterrupted_training(tmp_path):
    path = tmp_path / "vector.pt"
    factories = [lambda: _ToyEnv(False, 2), lambda: _ToyEnv(False, 3)]
    with closing(gym.vector.SyncVectorEnv(factories)) as env:
        model = _agent(
            env, normalize_obs=True, kl_beta=0.2, ref_update_interval=2, batch_size=3
        )
        model.learn_episodes(4)
        model.save(path)
        model.learn_episodes(4)
    with closing(gym.vector.SyncVectorEnv(factories)) as env:
        restored = GRPOAgent.load(path, env=env, device=torch.device("cpu"))
        assert restored.vectorized and restored.num_envs == 2
        restored.learn_episodes(4)
        assert restored.training_history == model.training_history
        assert restored.num_timesteps == model.num_timesteps
        assert restored.num_episodes == model.num_episodes == 8
        assert restored.update_count == model.update_count == 2
        for layer in ("policy", "ref_policy", "obs_normalizer", "optimizer"):
            torch.testing.assert_close(
                getattr(restored, layer).state_dict(),
                getattr(model, layer).state_dict(),
                rtol=0,
                atol=0,
            )
        obs, _ = env.reset(seed=123)
        np.testing.assert_array_equal(restored.predict(obs)[0], model.predict(obs)[0])


# ------------------------------------------------------------ end to end


def _stock_env(days):
    prices = [[50.0, 20.0], [51.0, 21.0], [52.0, 19.0], [53.0, 20.0], [52.0, 22.0]]
    df = pd.DataFrame(
        [
            {"date": f"2020-01-{day + 1:02d}", "tic": f"S{ticker}", "close": price}
            for day, row in enumerate(prices[:days])
            for ticker, price in enumerate(row)
        ]
    )
    df.index = df["date"].factorize()[0]
    return StockTradingEnv(
        df=df,
        stock_dim=2,
        hmax=100,
        initial_amount=10_000,
        num_stock_shares=[0, 0],
        buy_cost_pct=[0.001] * 2,
        sell_cost_pct=[0.001] * 2,
        reward_scaling=1.0,
        state_space=5,
        action_space=2,
        tech_indicator_list=[],
    )


@pytest.mark.parametrize("days", [1, 5])
def test_stock_trading_exact_reset_and_terminal_transition(days):
    env = _stock_env(days)
    obs, info = env.reset(seed=0)
    assert isinstance(obs, np.ndarray) and env.observation_space.contains(obs)
    assert info == {}
    for t in range(days):
        obs, reward, terminated, truncated, info = env.step(
            np.ones(2, dtype=np.float32)
        )
        assert isinstance(obs, list) and len(obs) == 5
        assert isinstance(reward, (float, np.floating))
        assert terminated is (t == days - 1)
        assert truncated is False and info == {}
    assert reward == 0.0
    rollout = _agent(env)._collect(2, None)
    np.testing.assert_array_equal(
        np.flatnonzero(rollout.dones), [days - 1, 2 * days - 1]
    )
    np.testing.assert_array_equal(rollout.rewards[rollout.dones], 0)


@pytest.mark.parametrize("mode", list(getattr(gym.vector, "AutoresetMode", ())))
def test_stock_vector_reset_and_terminal_rewards(mode):
    factories = [lambda: _stock_env(2), lambda: _stock_env(5)]
    with closing(gym.vector.SyncVectorEnv(factories, autoreset_mode=mode)) as env:
        model = _agent(env)
        rollout = model._collect(4, None)
        np.testing.assert_array_equal(np.flatnonzero(rollout.dones), [1, 3, 8, 10])
        np.testing.assert_array_equal(rollout.rewards[rollout.dones], 0)
        expected = np.tile([10000, 50, 20, 0, 0], (4, 1))
        np.testing.assert_array_equal(rollout.observations[[0, 2, 4, 9]], expected)
        assert math.isfinite(model._update(rollout)["loss"])


@pytest.mark.parametrize("score", ["return", "sharpe"])
@pytest.mark.parametrize("days", [1, 5])
def test_stock_trading_wrapper_and_memories(score, days):
    env = _stock_env(days)
    wrapper = GRPOAgentWrapper(env)
    kwargs = dict(
        score_mode=score, group_size=4, hidden_sizes=(16,), normalize_obs=True
    )
    before = kwargs.copy()
    model = wrapper.get_model(model_kwargs=kwargs, seed=42, device="cpu")
    assert model.config.seed == 42 and kwargs == before
    assert wrapper.train_model(model, total_timesteps=days * 4) is model
    assert model.num_episodes == 4
    assert all(map(math.isfinite, model.training_history[0].values()))
    account, actions = wrapper.DRL_prediction(model, env, deterministic=True)
    assert account.shape == (days, 2)
    assert list(account.columns) == ["date", "account_value"]
    assert actions.shape == (days - 1, 2)
    assert list(actions.columns) == ["S0", "S1"]
    assert list(actions.index) == list(account.date.iloc[:-1])
    assert np.isfinite(account.account_value).all()
    assert np.isfinite(actions.to_numpy(dtype=float)).all()
    pd.testing.assert_frame_equal(account, env.save_asset_memory())
    pd.testing.assert_frame_equal(actions, env.save_action_memory())


def _evaluate(model):
    """Mean first-episode return on the same 16 initial states each time."""
    obs, _ = model.env.reset(seed=123)
    returns = np.zeros(model.num_envs)
    finished = np.zeros(model.num_envs, dtype=bool)
    for _ in range(500):
        actions, _ = model.predict(obs)
        assert model.env.action_space.contains(actions)
        obs, reward, terminated, truncated, _ = model.env.step(actions)
        returns += reward * ~finished
        finished |= terminated | truncated
        if finished.all():
            break
    assert finished.all()
    return returns.mean()


@pytest.mark.parametrize(
    "name, mode", [("CartPole-v1", "rtg"), ("Pendulum-v1", "episode")]
)
def test_classic_control_improves_on_fixed_initial_states(name, mode):
    with closing(
        gym.vector.SyncVectorEnv([lambda: gym.make(name) for _ in range(16)])
    ) as env:
        model = GRPOAgent(
            env,
            device="cpu",
            seed=0,
            hidden_sizes=(32, 32),
            learning_rate=0.003,
            advantage_mode=mode,
            group_size=16,
            n_epochs=4,
            batch_size=128,
        )
        initial = _evaluate(model)
        model.learn_episodes(48)
        final = _evaluate(model)
        assert final > initial + 30, (initial, final)
        if name == "CartPole-v1":
            assert final > 70
        assert len(model.training_history) == 3
        assert all(
            math.isfinite(x) for row in model.training_history for x in row.values()
        )
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.policy.parameters()
        )
