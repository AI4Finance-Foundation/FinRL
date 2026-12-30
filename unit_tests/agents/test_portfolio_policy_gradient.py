from __future__ import annotations

import importlib
import importlib.util
import sys
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from finrl.agents.portfolio_optimization import architectures
from finrl.agents.portfolio_optimization.algorithms import PolicyGradient
from finrl.agents.portfolio_optimization.architectures import EI3
from finrl.agents.portfolio_optimization.architectures import EIIE
from finrl.agents.portfolio_optimization.architectures import GPM
from finrl.agents.portfolio_optimization.models import DRLAgent


class _DummyPortfolioEnv:
    def __init__(self, episode_length, portfolio_size=2, features=3, time_window=4):
        self.episode_length = episode_length
        self.portfolio_size = portfolio_size
        self.features = features
        self.time_window = time_window
        self._step = 0
        self.reset_calls = 0

    def reset(self):
        self._step = 0
        self.reset_calls += 1
        return self._observation()

    def step(self, action):
        self._step += 1
        done = self._step >= self.episode_length
        info = {
            "price_variation": np.array(
                [1.0] + [1.0 + 0.02 * (i + 1) for i in range(self.portfolio_size)],
                dtype=np.float32,
            ),
            "trf_mu": 0.999,
        }
        return self._observation(), 0.0, done, info

    def _observation(self):
        base = np.linspace(
            0.9,
            1.1,
            self.features * self.portfolio_size * self.time_window,
            dtype=np.float32,
        )
        return base.reshape(self.features, self.portfolio_size, self.time_window) + (
            0.01 * self._step
        )


def _eiie_kwargs(time_window=4):
    return {
        "initial_features": 3,
        "k_size": 2,
        "conv_mid_features": 2,
        "conv_final_features": 4,
        "time_window": time_window,
    }


@pytest.mark.parametrize(
    ("episode_length", "batch_size"),
    [(4, 4), (4, 2), (3, 1)],
)
def test_train_handles_episode_length_divisible_by_batch_size(
    episode_length, batch_size
):
    torch.manual_seed(0)
    env = _DummyPortfolioEnv(episode_length=episode_length)
    agent = PolicyGradient(
        env,
        policy=EIIE,
        policy_kwargs=_eiie_kwargs(),
        batch_size=batch_size,
        lr=1e-2,
    )
    initial_params = [p.detach().clone() for p in agent.train_policy.parameters()]

    batch_sizes = []
    original_step = agent._gradient_ascent

    def record_gradient_ascent(test=False):
        buf = agent.test_buffer if test else agent.train_buffer
        batch_sizes.append(len(buf))
        return original_step(test=test)

    agent._gradient_ascent = record_gradient_ascent
    agent.train(episodes=2)

    expected_batches = [batch_size] * (episode_length // batch_size) * 2
    assert batch_sizes == expected_batches
    assert len(agent.train_buffer) == 0
    assert all(torch.isfinite(p).all() for p in agent.train_policy.parameters())
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(initial_params, agent.train_policy.parameters())
    )


def test_train_flushes_partial_final_batch():
    torch.manual_seed(0)
    env = _DummyPortfolioEnv(episode_length=5)
    agent = PolicyGradient(
        env,
        policy=EIIE,
        policy_kwargs=_eiie_kwargs(),
        batch_size=2,
        lr=1e-2,
    )

    batch_sizes = []
    original_step = agent._gradient_ascent

    def record_gradient_ascent(test=False):
        buf = agent.test_buffer if test else agent.train_buffer
        batch_sizes.append(len(buf))
        return original_step(test=test)

    agent._gradient_ascent = record_gradient_ascent
    agent.train(episodes=1)

    assert batch_sizes == [2, 2, 1]
    assert len(agent.train_buffer) == 0


def test_gradient_ascent_is_noop_on_empty_buffers():
    torch.manual_seed(0)
    env = _DummyPortfolioEnv(episode_length=4)
    agent = PolicyGradient(
        env,
        policy=EIIE,
        policy_kwargs=_eiie_kwargs(),
        batch_size=2,
        lr=1e-2,
    )
    train_before = [p.detach().clone() for p in agent.train_policy.parameters()]
    agent._gradient_ascent(test=False)
    for before, after in zip(train_before, agent.train_policy.parameters()):
        assert torch.equal(before, after.detach())

    agent._setup_test(env, None, batch_size=2, lr=1e-2, optimizer=None)
    test_before = [p.detach().clone() for p in agent.test_policy.parameters()]
    agent._gradient_ascent(test=True)
    for before, after in zip(test_before, agent.test_policy.parameters()):
        assert torch.equal(before, after.detach())


def test_train_runs_validation_after_exact_batch_episode():
    torch.manual_seed(0)
    train_env = _DummyPortfolioEnv(episode_length=4)
    val_env = _DummyPortfolioEnv(episode_length=4)
    agent = PolicyGradient(
        train_env,
        policy=EIIE,
        policy_kwargs=_eiie_kwargs(),
        validation_env=val_env,
        batch_size=2,
        lr=1e-2,
    )

    agent.train(episodes=1)

    assert val_env.reset_calls == 1
    assert len(agent.train_buffer) == 0


def test_non_graph_policies_work_and_gpm_reports_missing_torch_geometric(monkeypatch):
    torch.manual_seed(0)
    env = _DummyPortfolioEnv(episode_length=4)
    model = DRLAgent(env).get_model(
        "pg",
        model_kwargs={"policy": EI3, "batch_size": 2, "lr": 1e-2},
        policy_kwargs={
            "initial_features": 3,
            "k_short": 2,
            "k_medium": 3,
            "conv_mid_features": 2,
            "conv_final_features": 4,
            "time_window": 4,
        },
    )
    model.train(episodes=1)
    assert len(model.train_buffer) == 0

    monkeypatch.setattr(architectures, "RGCNConv", None)
    with pytest.raises(ModuleNotFoundError, match="torch_geometric") as exc_info:
        GPM(
            edge_index=np.array([[0, 1], [1, 0]]),
            edge_type=np.array([0, 0]),
            nodes_to_select=[0, 1],
            time_window=4,
            k_short=2,
            k_medium=3,
        )
    assert exc_info.value.name == "torch_geometric"


class _BlockModuleFinder:
    def __init__(self, blocked_names):
        self.blocked_names = tuple(blocked_names)

    def find_spec(self, fullname, path=None, target=None):
        for blocked in self.blocked_names:
            if fullname == blocked or fullname.startswith(f"{blocked}."):
                raise ModuleNotFoundError(
                    f"No module named '{fullname}'",
                    name=fullname,
                )
        return None


@contextmanager
def _isolated_imports(prefixes, blocked=()):
    def _matches(name):
        return any(name == p or name.startswith(f"{p}.") for p in prefixes)

    saved = {
        name: sys.modules.pop(name) for name in list(sys.modules) if _matches(name)
    }
    finder = _BlockModuleFinder(blocked) if blocked else None
    if finder is not None:
        sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        if finder is not None and finder in sys.meta_path:
            sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if _matches(name):
                sys.modules.pop(name, None)
        sys.modules.update(saved)
        importlib.invalidate_caches()


def _load_architectures_fresh(module_name):
    spec = importlib.util.spec_from_file_location(module_name, architectures.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_architectures_defers_missing_top_level_torch_geometric():
    with _isolated_imports(("torch_geometric",), blocked=("torch_geometric",)):
        module = _load_architectures_fresh("_finrl_test_arch_missing_pyg")

    for symbol in ("Batch", "Data", "RGCNConv", "Sequential", "to_dense_batch"):
        assert getattr(module, symbol) is None

    assert isinstance(module.EIIE(**_eiie_kwargs()), torch.nn.Module)
    assert isinstance(
        module.EI3(initial_features=3, k_short=2, k_medium=3, time_window=4),
        torch.nn.Module,
    )
    with pytest.raises(ModuleNotFoundError, match="torch_geometric") as exc_info:
        module.GPM(
            edge_index=np.array([[0, 1], [1, 0]]),
            edge_type=np.array([0, 0]),
            nodes_to_select=[0, 1],
            time_window=4,
            k_short=2,
            k_medium=3,
        )
    assert exc_info.value.name == "torch_geometric"


def test_architectures_propagates_missing_pyg_transitive_dependency(
    tmp_path, monkeypatch
):
    pyg_dir = tmp_path / "torch_geometric"
    pyg_dir.mkdir()
    (pyg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pyg_dir / "data.py").write_text("import xxhash\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))

    with _isolated_imports(("torch_geometric", "xxhash"), blocked=("xxhash",)):
        with pytest.raises(ModuleNotFoundError) as exc_info:
            _load_architectures_fresh("_finrl_test_arch_missing_xxhash")

    assert exc_info.value.name == "xxhash"


def test_architectures_propagates_missing_pyg_submodule(tmp_path, monkeypatch):
    pyg_dir = tmp_path / "torch_geometric"
    pyg_dir.mkdir()
    (pyg_dir / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))

    with _isolated_imports(("torch_geometric",)):
        with pytest.raises(ModuleNotFoundError) as exc_info:
            _load_architectures_fresh("_finrl_test_arch_missing_submodule")

    assert exc_info.value.name == "torch_geometric.data"
