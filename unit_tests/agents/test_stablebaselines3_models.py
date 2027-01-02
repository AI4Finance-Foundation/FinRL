from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from sb3_contrib import CrossQ
from sb3_contrib import TQC

from finrl import config
from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.agents.stablebaselines3.models import DRLEnsembleAgent
from finrl.agents.stablebaselines3.models import MODEL_KWARGS
from finrl.agents.stablebaselines3.models import MODELS


@pytest.mark.parametrize("window_size", [1, 3])
def test_ensemble_prediction_saves_final_state(tmp_path, monkeypatch, window_size):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    dates = pd.date_range("2024-01-01", periods=window_size + 2).strftime("%Y-%m-%d")
    data = pd.DataFrame(
        [
            {"date": date, "tic": ticker, "close": close}
            for day, date in enumerate(dates)
            for ticker, close in [("AAA", 10.0 + day), ("BBB", 20.0 + day)]
        ]
    )
    agent = DRLEnsembleAgent(
        df=data,
        train_period=(dates[0], dates[1]),
        val_test_period=(dates[0], dates[-1]),
        rebalance_window=window_size,
        validation_window=1,
        stock_dim=2,
        hmax=10,
        initial_amount=1000,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        reward_scaling=1.0,
        state_space=5,
        action_space=2,
        tech_indicator_list=[],
        print_verbosity=10,
    )
    model = SimpleNamespace(predict=lambda obs: (np.zeros((1, 2)), None))
    state = agent.DRL_prediction(
        model, "ensemble", [], window_size, turbulence_threshold=None, initial=True
    )

    assert state == [1000, 10.0 + window_size, 20.0 + window_size, 0, 0]
    saved = pd.read_csv(results / f"last_state_ensemble_{window_size}.csv")
    assert saved["last_state"].tolist() == state


@pytest.fixture(scope="module")
def env():
    # A continuous-action env is all get_model needs; downloading real
    # market data for this is unnecessary weight for what is a
    # construction/API smoke test, not a strategy test.
    return gym.make("Pendulum-v1")


def test_tqc_and_crossq_are_registered():
    assert MODELS["tqc"] is TQC
    assert MODELS["crossq"] is CrossQ
    assert MODEL_KWARGS["tqc"] is config.TQC_PARAMS
    assert MODEL_KWARGS["crossq"] is config.CROSSQ_PARAMS


@pytest.mark.parametrize("model_name,model_cls", [("tqc", TQC), ("crossq", CrossQ)])
def test_get_model_builds_the_right_class(env, model_name, model_cls):
    agent = DRLAgent(env=env)
    model = agent.get_model(model_name, verbose=0)
    assert isinstance(model, model_cls)


@pytest.mark.parametrize("model_name", ["tqc", "crossq"])
def test_get_model_then_learn_runs_a_few_steps(env, model_name):
    # Same drop-in `predict`/`learn` API SAC/TD3 already exercise elsewhere
    # in this file's siblings -- this only pins that TQC/CrossQ do not
    # break DRLAgent's construction path, not that they trade well.
    agent = DRLAgent(env=env)
    model = agent.get_model(model_name, verbose=0)
    DRLAgent.train_model(
        model, tb_log_name=model_name, total_timesteps=64, callbacks=None
    )


def _make_ensemble_df(n_days: int) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days).strftime("%Y-%m-%d")
    rows = [
        {"date": date, "tic": "AAA", "close": 100.0 - idx, "turbulence": 1.0}
        for idx, date in enumerate(dates)
    ] + [
        {"date": date, "tic": "BBB", "close": 80.0 - 0.5 * idx, "turbulence": 1.0}
        for idx, date in enumerate(dates)
    ]
    df = pd.DataFrame(rows)
    df.index = df.date.factorize()[0]
    return df


def _make_ensemble_agent(
    df: pd.DataFrame, rebalance_window: int, validation_window: int
):
    dates = df["date"].unique().tolist()
    return DRLEnsembleAgent(
        df=df,
        train_period=(dates[0], dates[4]),
        val_test_period=(dates[4], dates[-1]),
        rebalance_window=rebalance_window,
        validation_window=validation_window,
        stock_dim=2,
        hmax=10,
        initial_amount=1000,
        buy_cost_pct=0.0,
        sell_cost_pct=0.0,
        reward_scaling=1.0,
        state_space=5,
        action_space=2,
        tech_indicator_list=[],
        print_verbosity=1000,
    )


def test_run_ensemble_strategy_skips_unconfigured_models_and_completes(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "trained_models").mkdir()
    df = _make_ensemble_df(16)
    agent = _make_ensemble_agent(df, rebalance_window=2, validation_window=4)

    summary = agent.run_ensemble_strategy(
        A2C_model_kwargs={"n_steps": 2, "learning_rate": 0.001},
        PPO_model_kwargs={"n_steps": 2, "batch_size": 2, "learning_rate": 0.001},
        DDPG_model_kwargs=None,
        SAC_model_kwargs=None,
        TD3_model_kwargs=None,
        timesteps_dict={"a2c": 8, "ppo": 8},
    )

    assert len(summary) == 3
    assert summary["Iter"].tolist() == [6, 8, 10]
    assert set(summary["Model Used"]).issubset({"A2C", "PPO"})
    assert summary[["DDPG Sharpe", "SAC Sharpe", "TD3 Sharpe"]].isna().all().all()
    assert (tmp_path / "results" / "account_value_trade_ensemble_6.csv").exists()
    assert (tmp_path / "results" / "account_value_trade_ensemble_8.csv").exists()
    assert (tmp_path / "results" / "account_value_trade_ensemble_10.csv").exists()


@pytest.mark.parametrize(
    "a2c_score, ppo_score, expected",
    [
        (-1.5, -1.2, "PPO"),
        (np.nan, -1.2, "PPO"),
        (2.5, np.nan, "A2C"),
        (np.nan, np.nan, "A2C"),
        (-1.5, np.inf, "PPO"),
        (0.5, 0.5, "A2C"),
    ],
)
def test_run_ensemble_strategy_selects_best_trained_model(
    tmp_path, monkeypatch, a2c_score, ppo_score, expected
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "trained_models").mkdir()
    df = _make_ensemble_df(12)
    agent = _make_ensemble_agent(df, rebalance_window=2, validation_window=4)

    sharpe_by_model = {"a2c": a2c_score, "ppo": ppo_score}
    monkeypatch.setattr(
        DRLEnsembleAgent,
        "get_validation_sharpe",
        staticmethod(lambda iteration, model_name: sharpe_by_model[model_name]),
    )

    summary = agent.run_ensemble_strategy(
        A2C_model_kwargs={"n_steps": 2, "learning_rate": 0.001},
        PPO_model_kwargs={"n_steps": 2, "batch_size": 2, "learning_rate": 0.001},
        DDPG_model_kwargs=None,
        SAC_model_kwargs=None,
        TD3_model_kwargs=None,
        timesteps_dict={"a2c": 8, "ppo": 8},
    )

    assert summary["Model Used"].tolist() == [expected]
    np.testing.assert_equal(summary["A2C Sharpe"].to_numpy(dtype=float), [a2c_score])
    np.testing.assert_equal(summary["PPO Sharpe"].to_numpy(dtype=float), [ppo_score])
    assert summary["DDPG Sharpe"].isna().all()
    assert (tmp_path / "results" / "account_value_trade_ensemble_6.csv").exists()
