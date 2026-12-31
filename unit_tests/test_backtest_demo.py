from __future__ import annotations

import runpy
import sys
from pathlib import Path
from unittest import mock

import numpy as np


def test_backtest_demo_builds_evaluation_environment(monkeypatch):
    models = mock.Mock()
    monkeypatch.setitem(sys.modules, "finrl.agents.elegantrl.models", models)
    script = Path(__file__).parents[1] / "finrl" / "test.py"

    with mock.patch("finrl.meta.data_processor.DataProcessor") as processor:
        processor.return_value.df_to_array.return_value = (
            np.array([[100.0], [101.0]]),
            np.zeros((2, 1)),
            np.zeros(2),
        )
        runpy.run_path(str(script), run_name="__main__")

    predict = models.DRLAgent.DRL_prediction
    predict.assert_called_once()
    env = predict.call_args.kwargs["environment"]
    assert not env.if_train
    assert env.action_dim == 1
