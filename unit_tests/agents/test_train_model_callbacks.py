from __future__ import annotations

import gymnasium as gym
import pytest
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CallbackList

from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.agents.stablebaselines3.models import DRLEnsembleAgent
from finrl.agents.stablebaselines3.models import TensorboardCallback


class _CountingCallback(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.steps = 0

    def _on_step(self) -> bool:
        self.steps += 1
        return True


@pytest.fixture(scope="module")
def env():
    with gym.make("Pendulum-v1") as training_env:
        yield training_env


@pytest.fixture(scope="module")
def model(env):
    return DRLAgent(env=env).get_model(
        "a2c", model_kwargs={"n_steps": 4}, verbose=0, seed=0
    )


def test_drl_agent_train_model_accepts_single_callback(model):
    cb = _CountingCallback()
    DRLAgent.train_model(
        model, tb_log_name="single_cb", total_timesteps=8, callbacks=cb
    )
    assert cb.steps == 8


def test_drl_agent_train_model_accepts_callback_list(model):
    cb1 = _CountingCallback()
    cb2 = _CountingCallback()
    cb_list = CallbackList([cb1, cb2])
    DRLAgent.train_model(
        model, tb_log_name="cb_list", total_timesteps=8, callbacks=cb_list
    )
    assert cb1.steps == 8
    assert cb2.steps == 8


def test_drl_agent_train_model_accepts_functional_callback(model):
    calls = [0]

    def fn_callback(_locals, _globals) -> bool:
        calls[0] += 1
        return True

    DRLAgent.train_model(
        model, tb_log_name="fn_cb", total_timesteps=8, callbacks=fn_callback
    )
    assert calls[0] == 8


def test_drl_agent_train_model_accepts_sequence_and_none(model):
    cb1 = _CountingCallback()
    cb2 = _CountingCallback()
    tb = TensorboardCallback()
    DRLAgent.train_model(
        model, tb_log_name="list_cb", total_timesteps=8, callbacks=[cb1, cb2, tb]
    )
    assert cb1.steps == 8
    assert cb2.steps == 8
    assert tb.n_calls == 8

    DRLAgent.train_model(
        model, tb_log_name="none_cb", total_timesteps=8, callbacks=None
    )
    DRLAgent.train_model(model, tb_log_name="empty_cb", total_timesteps=8, callbacks=[])


def test_ensemble_train_model_accepts_single_and_list_callbacks(
    model, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "finrl.agents.stablebaselines3.models.config.TRAINED_MODEL_DIR", str(tmp_path)
    )
    single_cb = _CountingCallback()
    DRLEnsembleAgent.train_model(
        model,
        model_name="a2c",
        tb_log_name="ensemble_single",
        iter_num=0,
        total_timesteps=8,
        callbacks=single_cb,
    )
    assert single_cb.steps == 8
    assert (tmp_path / "A2C_0k_0.zip").exists()

    cb1 = _CountingCallback()
    cb2 = _CountingCallback()
    DRLEnsembleAgent.train_model(
        model,
        model_name="a2c",
        tb_log_name="ensemble_list",
        iter_num=1,
        total_timesteps=8,
        callbacks=[cb1, cb2],
    )
    assert cb1.steps == 8
    assert cb2.steps == 8
    assert (tmp_path / "A2C_0k_1.zip").exists()


def test_train_model_honors_stop_signal_in_mixed_callbacks(model):
    cb = _CountingCallback()

    def stop(_locals, _globals):
        return False

    DRLAgent.train_model(
        model, tb_log_name="mixed", total_timesteps=8, callbacks=[cb, stop]
    )
    assert cb.steps == 1


def test_train_model_rejects_uninstantiated_callback(model):
    with pytest.raises(TypeError, match="callback instance"):
        DRLAgent.train_model(
            model, tb_log_name="invalid", total_timesteps=8, callbacks=_CountingCallback
        )
