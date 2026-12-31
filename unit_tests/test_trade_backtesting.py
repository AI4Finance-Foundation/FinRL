from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from finrl import trade
from finrl.agents.stablebaselines3.models import DRLAgent as DRLAgent_sb3
from finrl.meta.data_processor import DataProcessor
from finrl.meta.env_stock_trading.env_stocktrading_np import StockTradingEnv


@pytest.mark.parametrize(
    "if_vix, expected_add_vix, expected_risk",
    [
        (False, False, [0.0, 0.0, 0.0, 0.0]),
        (True, True, [15.0, 16.0, 17.0, 18.0]),
    ],
)
def test_trade_backtesting_forwards_if_vix_and_returns_assets(
    monkeypatch, if_vix, expected_add_vix, expected_risk
):
    prices = pd.DataFrame(
        {
            "timestamp": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "tic": "EURUSD",
            "close": [1.10, 1.12, 1.15, 1.14],
        }
    )
    vix_calls = []
    turb_calls = []

    def tracked_add_vix(self, df):
        vix_calls.append(True)
        return df.assign(VIXY=[15.0, 16.0, 17.0, 18.0])

    orig_add_turb = DataProcessor.add_turbulence

    def tracked_add_turb(self, df):
        turb_calls.append(True)
        return orig_add_turb(self, df)

    expected_assets = [1000000.0, 1000000.0, 1000000.0, 1000000.0]
    captured_env_config = []
    orig_env_init = StockTradingEnv.__init__

    def spy_env_init(self, config, *args, **kwargs):
        captured_env_config.append(config)
        orig_env_init(self, config, *args, **kwargs)

    monkeypatch.setattr(DataProcessor, "download_data", lambda self, *a, **k: prices)
    monkeypatch.setattr(DataProcessor, "add_vix", tracked_add_vix)
    monkeypatch.setattr(DataProcessor, "add_turbulence", tracked_add_turb)
    monkeypatch.setattr(StockTradingEnv, "__init__", spy_env_init)

    with patch.object(
        DRLAgent_sb3,
        "DRL_prediction_load_from_file",
        return_value=expected_assets,
    ) as predict:
        result = trade(
            start_date="2024-01-02",
            end_date="2024-01-05",
            ticker_list=["EURUSD"],
            data_source="fxmacrodata",
            time_interval="1D",
            technical_indicator_list=[],
            drl_lib="stable_baselines3",
            env=StockTradingEnv,
            model_name="ppo",
            API_KEY="",
            API_SECRET="",
            API_BASE_URL="",
            trade_mode="backtesting",
            if_vix=if_vix,
        )

    assert bool(vix_calls) is expected_add_vix
    assert bool(turb_calls) is (not expected_add_vix)
    assert captured_env_config[0]["if_train"] is False
    assert captured_env_config[0]["turbulence_array"].tolist() == pytest.approx(
        expected_risk
    )
    assert result == pytest.approx(expected_assets)
    predict.assert_called_once()
