from __future__ import annotations

import importlib.util
import sys
import types

import optuna
import pytest


@pytest.fixture
def logging_callback_cls(monkeypatch):
    # On origin/master, tune_sb3 imports hyperparams_opt which imports `utils`
    # (an unrelated missing module addressed in open PR #1384). Stub it only
    # when absent so these tests work standalone and in any merge order.
    if importlib.util.find_spec("utils") is None and "utils" not in sys.modules:
        stub = types.ModuleType("utils")
        stub.linear_schedule = lambda initial_value: (
            lambda progress_remaining: progress_remaining * initial_value
        )
        monkeypatch.setitem(sys.modules, "utils", stub)

    from finrl.agents.stablebaselines3.tune_sb3 import LoggingCallback

    return LoggingCallback


def test_logging_callback_does_not_stop_while_improving_above_threshold(
    logging_callback_cls,
):
    cb = logging_callback_cls(threshold=0.1, trial_number=2, patience=3)
    study = optuna.create_study(direction="maximize")
    seen: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        val = float(trial.number + 1)
        seen.append(val)
        return val

    study.optimize(objective, n_trials=20, callbacks=[cb])

    assert len(seen) == 20
    assert study.best_value == pytest.approx(20.0)
    assert study.user_attrs["previous_best_value"] == pytest.approx(20.0)
    assert cb.cb_list == []


def test_logging_callback_stops_after_patience_stagnant_trials(logging_callback_cls):
    cb = logging_callback_cls(threshold=0.05, trial_number=2, patience=3)
    study = optuna.create_study(direction="maximize")
    seen: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        seen.append(2.0)
        return 2.0

    study.optimize(objective, n_trials=20, callbacks=[cb])

    # Trials 0, 1, 2 precede the check; trials 3, 4, 5, 6 exceed patience=3.
    assert len(seen) == 7
    assert study.best_value == pytest.approx(2.0)
    assert cb.cb_list == [3, 4, 5, 6]


def test_logging_callback_resets_patience_after_threshold_breakthrough(
    logging_callback_cls,
):
    cb = logging_callback_cls(threshold=0.1, trial_number=2, patience=3)
    study = optuna.create_study(direction="maximize")
    schedule = [1.0, 1.0, 1.0, 1.0, 1.0, 5.0] + [5.0] * 10
    seen: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        val = schedule[trial.number]
        seen.append(val)
        return val

    study.optimize(objective, n_trials=len(schedule), callbacks=[cb])

    # Trials 3 and 4 stagnate, trial 5 jumps from 1.0 to 5.0 and resets patience,
    # then trials 6, 7, 8, 9 stagnate and stop the study at trial 9 (10 trials).
    assert len(seen) == 10
    assert study.best_value == pytest.approx(5.0)
    assert cb.cb_list == [6, 7, 8, 9]


def test_logging_callback_handles_missing_previous_best_value(logging_callback_cls):
    cb = logging_callback_cls(threshold=0.1, trial_number=0, patience=2)
    study = optuna.create_study(direction="maximize")
    study.add_trial(optuna.trial.create_trial(value=1.0))
    seen: list[float] = []

    def objective(trial: optuna.Trial) -> float:
        val = float(trial.number + 1)
        seen.append(val)
        return val

    # Callback starts after trial 0 without `previous_best_value` in user_attrs.
    study.optimize(objective, n_trials=6, callbacks=[cb])

    assert len(seen) == 6
    assert study.best_value == pytest.approx(7.0)
    assert study.user_attrs["previous_best_value"] == pytest.approx(7.0)
    assert cb.cb_list == []
