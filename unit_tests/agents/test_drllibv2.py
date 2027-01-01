"""Regression tests for finrl.agents.rllib.drllibv2."""

from __future__ import annotations

import contextlib
import importlib
import sys
import types

import pytest

pytest.importorskip("ray")
pytest.importorskip("ray.tune")

from ray.tune.trainable import Trainable  # noqa: E402


@contextlib.contextmanager
def _import_drllibv2():
    try:
        import ray.rllib.algorithms  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        yield importlib.import_module("finrl.agents.rllib.drllibv2")
        return

    tree_mod = types.ModuleType("tree")
    rllib_pkg = types.ModuleType("ray.rllib")
    rllib_pkg.__path__ = []
    rllib_alg = types.ModuleType("ray.rllib.algorithms")
    rllib_alg.Algorithm = object
    rllib_pkg.algorithms = rllib_alg

    stubbed = {
        "tree": tree_mod,
        "ray.rllib": rllib_pkg,
        "ray.rllib.algorithms": rllib_alg,
    }
    saved = {name: sys.modules.get(name) for name in stubbed}
    had_drllibv2 = "finrl.agents.rllib.drllibv2" in sys.modules
    saved_drllibv2 = sys.modules.get("finrl.agents.rllib.drllibv2")
    sys.modules.update(stubbed)
    sys.modules.pop("finrl.agents.rllib.drllibv2", None)
    try:
        yield importlib.import_module("finrl.agents.rllib.drllibv2")
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        if had_drllibv2:
            sys.modules["finrl.agents.rllib.drllibv2"] = saved_drllibv2
        else:
            sys.modules.pop("finrl.agents.rllib.drllibv2", None)


class _DummyPPO(Trainable):
    def step(self):
        return {"episode_reward_mean": 1.0}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ppo", "PPO"),
        ("sac", "SAC"),
        ("PPO", "PPO"),
        ("custom_agent", "custom_agent"),
        ("AlphaZero", "AlphaZero"),
        (_DummyPPO, _DummyPPO),
    ],
)
def test_drllibv2_trainable(name, expected):
    with _import_drllibv2() as drllibv2:
        agent = drllibv2.DRLlibv2(
            trainable=name, train_env_name="StockTrading_train", params={"lr": 1e-4}
        )
        assert agent.trainable == expected
