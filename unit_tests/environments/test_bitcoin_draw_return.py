from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from finrl.meta.env_cryptocurrency_trading.env_btc_ccxt import BitcoinEnv


class _StubAgent:
    device = "cpu"

    def __init__(self, actions):
        self._actions = list(actions)
        self._index = 0

    def init(self, net_dim, state_dim, action_dim):
        self.init_args = (net_dim, state_dim, action_dim)

    def save_load_model(self, cwd, if_save):
        self.load_args = (cwd, if_save)

    def act(self, s_tensor):
        value = self._actions[self._index]
        self._index += 1
        return torch.tensor([[value]], dtype=torch.float32, device=self.device)


def test_draw_cumulative_return_tracks_all_steps_and_initial_account(tmp_path):
    prices = np.array([[100.0], [110.0], [121.0], [133.1]])
    env = BitcoinEnv(
        price_ary=prices,
        tech_ary=np.zeros((4, 7)),
        time_frequency=1,
        initial_account=1000.0,
        transaction_fee_percent=0.001,
    )
    args = SimpleNamespace(
        agent=_StubAgent([2.0, 0.0, 0.0]),
        net_dim=16,
        cwd=str(tmp_path),
    )

    episode_returns, btc_returns = env.draw_cumulative_return(args, torch)

    assert episode_returns == pytest.approx([1.0, 1.0198, 1.0418, 1.066])
    assert btc_returns == pytest.approx([1.0, 1.1, 1.21, 1.331])
    assert episode_returns[-1] == pytest.approx(env.episode_return)
    assert (tmp_path / "cumulative_return.jpg").stat().st_size > 0
