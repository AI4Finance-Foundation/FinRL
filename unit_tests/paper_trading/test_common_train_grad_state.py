"""Regression tests for preserving PyTorch global grad state in common.train_agent."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from finrl.meta.paper_trading import common


class _TinyEnv:
    env_name = "TinyEnv"

    def __init__(self, fail_step: bool = False, **kwargs) -> None:
        self.state_dim = 4
        self.action_dim = 2
        self.if_discrete = False
        self._steps = 0
        self._fail_step = fail_step

    def reset(self):
        self._steps = 0
        return np.zeros(4, dtype=np.float32)

    def step(self, action):
        self._steps += 1
        if self._fail_step:
            raise RuntimeError("step failure")
        return np.zeros(4, dtype=np.float32), 0.5, self._steps >= 3, {}


def _make_config(tmp_path, env_cls=_TinyEnv):
    cfg = common.Config(
        agent_class=common.AgentPPO,
        env_class=env_cls,
        env_args={
            "env_name": "TinyEnv",
            "state_dim": 4,
            "action_dim": 2,
            "if_discrete": False,
        },
    )
    cfg.gpu_id = -1
    cfg.net_dims = (8, 8)
    cfg.horizon_len = 16
    cfg.batch_size = 8
    cfg.break_step = 8
    cfg.eval_times = 1
    cfg.cwd = str(tmp_path / "train_run")
    return cfg


def _compute_linear_grad() -> list[float]:
    layer = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.5)
    x = torch.tensor([[2.0, 4.0]], dtype=torch.float32)
    loss = (layer(x) * x).sum()
    loss.backward()
    return layer.weight.grad.detach().cpu().tolist()[0]


def test_train_agent_restores_enabled_grad_state(tmp_path):
    assert torch.is_grad_enabled() is True
    cfg = _make_config(tmp_path)

    common.train_agent(cfg)

    assert torch.is_grad_enabled() is True
    assert (tmp_path / "train_run" / "actor.pth").is_file()
    np.testing.assert_allclose(_compute_linear_grad(), [12.0, 24.0])


def test_train_agent_restores_grad_state_after_exception(tmp_path):
    assert torch.is_grad_enabled() is True
    cfg = _make_config(
        tmp_path,
        env_cls=lambda **kw: _TinyEnv(fail_step=True, **kw),
    )

    with pytest.raises(RuntimeError, match="step failure"):
        common.train_agent(cfg)

    assert torch.is_grad_enabled() is True
    np.testing.assert_allclose(_compute_linear_grad(), [12.0, 24.0])


def test_train_agent_preserves_disabled_grad_state(tmp_path):
    cfg = _make_config(tmp_path)
    with torch.no_grad():
        assert torch.is_grad_enabled() is False
        common.train_agent(cfg)
        assert torch.is_grad_enabled() is False

    assert torch.is_grad_enabled() is True
