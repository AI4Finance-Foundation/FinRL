from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from finrl.agents.stablebaselines3.models import DRLAgent
from finrl.meta.env_stock_trading.env_stocktrading import StockTradingEnv


def _env(tickers, dates):
    data = pd.DataFrame(
        [(date, ticker, 10.0) for date in dates for ticker in tickers],
        columns=["date", "tic", "close"],
    )
    data.index = data.date.factorize()[0]
    n = len(tickers)
    return StockTradingEnv(
        df=data,
        stock_dim=n,
        hmax=10,
        initial_amount=1000,
        num_stock_shares=[0] * n,
        buy_cost_pct=[0.0] * n,
        sell_cost_pct=[0.0] * n,
        reward_scaling=1,
        state_space=1 + 2 * n,
        action_space=n,
        tech_indicator_list=[],
    )


@pytest.mark.parametrize("tickers", [["A"], ["A", "B"]])
def test_single_date_returns_initial_balance_and_no_actions(tickers):
    model = Mock()
    model.predict.return_value = np.zeros((1, len(tickers))), None
    env = _env(tickers, ["2025-01-02"])

    account, actions = DRLAgent.DRL_prediction(model, env)

    assert account.to_dict("list") == {"date": ["2025-01-02"], "account_value": [1000]}
    assert actions.empty
    assert actions.columns.tolist() == (
        ["date", "actions"] if len(tickers) == 1 else tickers
    )
    model.predict.assert_not_called()


def test_two_dates_keep_the_first_action():
    model = Mock()
    model.predict.return_value = np.array([[0.5, 0.0]]), None
    env = _env(["A", "B"], ["2025-01-02", "2025-01-03"])

    account, actions = DRLAgent.DRL_prediction(model, env)

    assert account["date"].tolist() == ["2025-01-02", "2025-01-03"]
    assert actions.loc["2025-01-02"].tolist() == [5, 0]
