from __future__ import annotations

from unittest import mock

import pandas as pd
import pytest

from finrl import test as backtest
from finrl import train
from finrl.meta.data_processor import DataProcessor


@pytest.mark.parametrize("run", [train, backtest])
@pytest.mark.parametrize("if_vix, expected", [(False, [0, 0]), (True, [15, 16])])
def test_risk_indicator_reaches_environment(monkeypatch, run, if_vix, expected):
    prices = pd.DataFrame(
        {
            "timestamp": ["2024-01-02", "2024-01-03"],
            "tic": "EURUSD",
            "close": [1.1, 1.2],
        }
    )
    monkeypatch.setattr(DataProcessor, "download_data", mock.Mock(return_value=prices))
    # FXMacroData normally returns zeros for both risk indicators.
    add_vix = mock.Mock(side_effect=lambda df: df.assign(VIXY=[15, 16]))
    monkeypatch.setattr(DataProcessor, "add_vix", add_vix)
    env = mock.Mock()

    with mock.patch("finrl.agents.stablebaselines3.models.DRLAgent"):
        run(
            start_date="2024-01-02",
            end_date="2024-01-04",
            ticker_list=["EURUSD"],
            data_source="fxmacrodata",
            time_interval="1D",
            technical_indicator_list=[],
            drl_lib="stable_baselines3",
            env=env,
            model_name="ppo",
            if_vix=if_vix,
        )

    assert add_vix.called == if_vix
    assert env.call_args.kwargs["config"]["turbulence_array"].tolist() == expected
