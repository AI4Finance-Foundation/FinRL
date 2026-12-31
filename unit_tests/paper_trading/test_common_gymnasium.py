"""Regression tests for Gymnasium step/reset unpacking in paper_trading.common.

``finrl.meta.env_stock_trading.env_stocktrading_np.StockTradingEnv`` implements
the Gymnasium API (2-tuple ``reset()`` and 5-tuple ``step()``), whereas
``finrl.meta.paper_trading.common`` previously expected 4-tuple ``step()``
results (and an unwrapped ``reset()`` value in ``DRL_prediction``), causing
``ValueError: too many values to unpack (expected 4)`` (issue #1011).

Minimal stubs replace optional heavy/external dependencies (``torch``, ``gym``,
``gymnasium``, ``alpaca_trade_api``, ``pandas_market_calendars``, ``yfinance``)
so these tests run in lightweight environments.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).parents[2]
ENV_PATH = REPO_ROOT / "finrl" / "meta" / "env_stock_trading" / "env_stocktrading_np.py"
COMMON_PATH = REPO_ROOT / "finrl" / "meta" / "paper_trading" / "common.py"


class _FakeTensor:
    def __init__(self, arr, dtype=None):
        self._arr = np.asarray(arr, dtype=dtype)

    @property
    def shape(self):
        return self._arr.shape

    def to(self, device=None):
        return self

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self._arr, dim))

    def squeeze(self, dim):
        return _FakeTensor(np.squeeze(self._arr, axis=dim))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def type(self, dt):
        return _FakeTensor(self._arr.astype(dt))

    def __getitem__(self, idx):
        return _FakeTensor(self._arr[idx])

    def __setitem__(self, idx, val):
        self._arr[idx] = val._arr if isinstance(val, _FakeTensor) else val

    def __mul__(self, other):
        return _FakeTensor(self._arr * other)

    def __rsub__(self, other):
        return _FakeTensor(other - self._arr)


class _FakeActor:
    def __init__(self, action_dim):
        self._action_dim = action_dim

    def parameters(self):
        return iter([types.SimpleNamespace(device="cpu")])

    def __call__(self, state):
        return _FakeTensor(np.zeros((1, self._action_dim), dtype=np.float32))

    def load_state_dict(self, state_dict):
        pass


def _load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def paper_trading_modules(monkeypatch):
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _FakeTensor
    torch_mod.float32 = np.float32
    torch_mod.bool = np.bool_
    torch_mod.zeros = lambda shape, dtype=np.float32: _FakeTensor(
        np.zeros(shape, dtype=dtype)
    )
    torch_mod.as_tensor = lambda data, dtype=np.float32, device=None: _FakeTensor(
        data, dtype=dtype
    )
    torch_mod.tensor = torch_mod.as_tensor
    torch_mod.device = lambda s: s
    torch_mod.no_grad = contextlib.nullcontext
    torch_mod.load = lambda *args, **kwargs: {}

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = object
    nn_mod.Parameter = lambda t, requires_grad=True: t
    nn_mod.Sequential = lambda *args: None
    nn_mod.Linear = lambda *args: None
    nn_mod.ReLU = lambda *args: None
    nn_mod.SmoothL1Loss = lambda *args: None
    torch_mod.nn = nn_mod

    dist_mod = types.ModuleType("torch.distributions")
    dist_norm_mod = types.ModuleType("torch.distributions.normal")
    dist_norm_mod.Normal = object

    gym_mod = types.ModuleType("gym")
    gym_mod.Wrapper = object
    gym_mod.Env = object
    gym_mod.spaces = types.SimpleNamespace(
        Box=lambda **kwargs: None, Discrete=type("Discrete", (), {})
    )

    gymnasium_mod = types.ModuleType("gymnasium")
    gymnasium_mod.Env = type(
        "Env", (), {"reset": lambda self, seed=None, options=None: None}
    )
    gymnasium_mod.spaces = gym_mod.spaces

    stubs = {
        "torch": torch_mod,
        "torch.nn": nn_mod,
        "torch.distributions": dist_mod,
        "torch.distributions.normal": dist_norm_mod,
        "gym": gym_mod,
        "gymnasium": gymnasium_mod,
        "alpaca_trade_api": types.ModuleType("alpaca_trade_api"),
        "pandas_market_calendars": types.ModuleType("pandas_market_calendars"),
        "yfinance": types.ModuleType("yfinance"),
        "finrl.meta.data_processor": types.SimpleNamespace(DataProcessor=object),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    env_mod = _load_module(monkeypatch, "_test_env_stocktrading_np", ENV_PATH)
    common = _load_module(monkeypatch, "_test_paper_trading_common", COMMON_PATH)
    return env_mod, common


@pytest.fixture
def stock_env_config():
    return {
        "price_array": np.array(
            [[10.0, 20.0], [11.0, 19.0], [12.0, 21.0]], dtype=np.float32
        ),
        "tech_array": np.zeros((3, 4), dtype=np.float32),
        "turbulence_array": np.zeros(3, dtype=np.float32),
        "if_train": False,
    }


def _make_agent(common, state_dim, action_dim, initial_state):
    agent = object.__new__(common.AgentPPO)
    agent.state_dim = state_dim
    agent.action_dim = action_dim
    agent.device = "cpu"
    agent.reward_scale = 1.0
    agent.states = initial_state[np.newaxis, :].copy()
    agent.act = types.SimpleNamespace(
        get_action=lambda s: (
            _FakeTensor(np.zeros((1, action_dim), dtype=np.float32)),
            _FakeTensor(np.zeros(1, dtype=np.float32)),
        ),
        convert_action_for_env=lambda a: a,
    )
    return agent


def test_explore_env_handles_gymnasium_step_and_reset(
    paper_trading_modules, stock_env_config
):
    env_mod, common = paper_trading_modules
    env = env_mod.StockTradingEnv(stock_env_config)
    initial_state, _ = env.reset()
    agent = _make_agent(common, env.state_dim, env.action_dim, initial_state)

    states, actions, logprobs, rewards, undones = agent.explore_env(env, horizon_len=3)

    assert states.shape == (3, env.state_dim)
    assert actions.shape == (3, env.action_dim)
    assert logprobs.shape == (3,)
    assert rewards.shape == (3, 1)
    np.testing.assert_array_equal(undones.numpy().ravel(), [1.0, 0.0, 1.0])
    assert agent.states.shape == (1, env.state_dim)


def test_explore_env_treats_truncated_as_done(paper_trading_modules):
    _, common = paper_trading_modules
    reset_calls = 0

    class TruncatingEnv:
        def reset(self):
            nonlocal reset_calls
            reset_calls += 1
            return np.array([1.0, 2.0], dtype=np.float32), {}

        def step(self, action):
            return np.array([3.0, 4.0], dtype=np.float32), 1.0, False, True, {}

    env = TruncatingEnv()
    agent = _make_agent(common, 2, 1, np.array([0.0, 0.0], dtype=np.float32))

    _, _, _, _, undones = agent.explore_env(env, horizon_len=2)

    np.testing.assert_array_equal(undones.numpy().ravel(), [0.0, 0.0])
    assert reset_calls == 2
    np.testing.assert_array_equal(agent.states[0], [1.0, 2.0])


def test_explore_env_accepts_legacy_four_tuple_env(paper_trading_modules):
    _, common = paper_trading_modules

    class LegacyEnv:
        def __init__(self):
            self.calls = 0

        def reset(self):
            return np.array([0.5, 1.5], dtype=np.float32)

        def step(self, action):
            self.calls += 1
            return (
                np.array([2.5, 3.5], dtype=np.float32),
                0.5,
                self.calls == 2,
                {},
            )

    env = LegacyEnv()
    agent = _make_agent(common, 2, 1, env.reset())

    _, _, _, _, undones = agent.explore_env(env, horizon_len=2)

    np.testing.assert_array_equal(undones.numpy().ravel(), [1.0, 0.0])
    np.testing.assert_array_equal(agent.states[0], [0.5, 1.5])


def test_explore_env_rejects_invalid_step_tuple_length(paper_trading_modules):
    _, common = paper_trading_modules

    class BadEnv:
        def reset(self):
            return np.zeros(2, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(2, dtype=np.float32), 0.0, False

    agent = _make_agent(common, 2, 1, np.zeros(2, dtype=np.float32))
    with pytest.raises(ValueError):
        agent.explore_env(BadEnv(), horizon_len=1)


def test_get_rewards_and_steps_handles_gymnasium_env(
    paper_trading_modules, stock_env_config
):
    env_mod, common = paper_trading_modules
    env = env_mod.StockTradingEnv(stock_env_config)

    cumulative_reward, episode_steps = common.get_rewards_and_steps(
        env, _FakeActor(env.action_dim)
    )

    assert episode_steps == env.max_step
    assert np.isfinite(cumulative_reward)


def test_pendulum_env_handles_gymnasium_and_legacy_tuples(paper_trading_modules):
    _, common = paper_trading_modules

    class FiveTupleEnv:
        def reset(self):
            return np.array([1.0, 2.0, 3.0], dtype=np.float32), {}

        def step(self, action):
            return np.array([4.0, 5.0, 6.0], dtype=np.float32), 2.5, False, True, {}

    class FourTupleEnv:
        def reset(self):
            return np.array([7.0, 8.0, 9.0], dtype=np.float32)

        def step(self, action):
            return np.array([1.0, 0.0, -1.0], dtype=np.float32), -1.0, True, {"ok": 1}

    pend = object.__new__(common.PendulumEnv)
    pend.state_dim = 3

    pend.env = FiveTupleEnv()
    np.testing.assert_array_equal(pend.reset(), [1.0, 2.0, 3.0])
    state, reward, done, info = pend.step(np.array([0.0], dtype=np.float32))
    np.testing.assert_array_equal(state, [4.0, 5.0, 6.0])
    assert reward == 2.5
    assert done is True
    assert info == {}

    pend.env = FourTupleEnv()
    np.testing.assert_array_equal(pend.reset(), [7.0, 8.0, 9.0])
    state, reward, done, info = pend.step(np.array([0.0], dtype=np.float32))
    np.testing.assert_array_equal(state, [1.0, 0.0, -1.0])
    assert reward == -1.0
    assert done is True
    assert info == {"ok": 1}


def test_drl_prediction_handles_gymnasium_env(
    monkeypatch, paper_trading_modules, stock_env_config
):
    env_mod, common = paper_trading_modules
    env = env_mod.StockTradingEnv(stock_env_config)
    monkeypatch.setitem(
        common.MODELS,
        "ppo",
        lambda net_dim, state_dim, action_dim: types.SimpleNamespace(
            act=_FakeActor(action_dim), device="cpu"
        ),
    )

    assets = common.DRLAgent.DRL_prediction("ppo", ".", [8], env)

    assert len(assets) == env.max_step + 1
    assert np.all(np.isfinite(assets))
