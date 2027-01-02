from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CryptoEnv(gym.Env):
    def __init__(
        self,
        config,
        lookback=1,
        initial_capital=1e6,
        buy_cost_pct=1e-3,
        sell_cost_pct=1e-3,
        gamma=0.99,
    ):
        self.lookback = lookback
        self.initial_total_asset = initial_capital
        self.initial_cash = initial_capital
        self.buy_cost_pct = buy_cost_pct
        self.sell_cost_pct = sell_cost_pct
        self.max_stock = 1
        self.gamma = gamma
        self.price_array = config["price_array"]
        self.tech_array = config["tech_array"]
        self._generate_action_normalizer()
        self.crypto_num = self.price_array.shape[1]
        self.max_step = self.price_array.shape[0] - lookback

        # reset
        self.time = lookback - 1
        self.cash = self.initial_cash
        self.current_price = self.price_array[self.time]
        self.current_tech = self.tech_array[self.time]
        self.stocks = np.zeros(self.crypto_num, dtype=np.float32)

        self.total_asset = self.cash + (self.stocks * self.price_array[self.time]).sum()
        self.episode_return = 0.0
        self.gamma_return = 0.0

        """env information"""
        self.env_name = "MulticryptoEnv"
        self.state_dim = 1 + self.crypto_num + self.tech_array.shape[1] * lookback
        self.action_dim = self.price_array.shape[1]
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1, 1, shape=(self.action_dim,), dtype=np.float32
        )
        self.if_discrete = False
        self.target_return = 10

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.time = self.lookback - 1
        self.current_price = self.price_array[self.time]
        self.current_tech = self.tech_array[self.time]
        self.cash = self.initial_cash  # reset()
        self.stocks = np.zeros(self.crypto_num, dtype=np.float32)
        self.total_asset = self.cash + (self.stocks * self.price_array[self.time]).sum()
        self.episode_return = 0.0
        self.gamma_return = 0.0
        self.cumu_return = 1.0

        return self.get_state(), {}

    def step(self, actions) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.time += 1

        price = self.price_array[self.time]
        # a price of 0 is missing data: coins held keep their last known price
        self.current_price = np.where(price > 0, price, self.current_price)
        actions = np.asarray(actions) * self.action_norm_vector

        for index in np.where(actions < 0)[0]:  # sell_index:
            if price[index] > 0:  # Sell only if current asset is > 0
                sell_num_shares = min(self.stocks[index], -actions[index])
                self.stocks[index] -= sell_num_shares
                self.cash += price[index] * sell_num_shares * (1 - self.sell_cost_pct)

        for index in np.where(actions > 0)[0]:  # buy_index:
            if (
                price[index] > 0
            ):  # Buy only if the price is > 0 (no missing data in this particular date)
                # coins are divisible: a purchase limited by cash need not be whole
                buy_num_shares = min(
                    self.cash / (price[index] * (1 + self.buy_cost_pct)),
                    actions[index],
                )
                self.stocks[index] += buy_num_shares
                self.cash -= price[index] * buy_num_shares * (1 + self.buy_cost_pct)
                self.cash = max(self.cash, 0.0)  # rounding can leave it below zero

        """update time"""
        done = self.time == self.price_array.shape[0] - 1
        state = self.get_state()
        next_total_asset = self.cash + (self.stocks * self.current_price).sum()
        reward = (next_total_asset - self.total_asset) * 2**-16
        self.total_asset = next_total_asset
        self.gamma_return = self.gamma_return * self.gamma + reward
        self.cumu_return = self.total_asset / self.initial_cash
        if done:
            reward = self.gamma_return
            self.episode_return = self.total_asset / self.initial_cash
        return state, float(reward), done, False, {}

    def get_state(self):
        state = np.hstack((self.cash * 2**-18, self.stocks * 2**-3))
        for i in range(self.lookback):
            tech_i = self.tech_array[self.time - i]
            normalized_tech_i = tech_i * 2**-15
            state = np.hstack((state, normalized_tech_i)).astype(np.float32)
        return state

    def close(self):
        pass

    def _generate_action_normalizer(self):
        # normalize action to adjust for large price differences in cryptocurrencies:
        # an action of 1 stands for 10,000 to 100,000 in cash at the first price
        action_norm_vector = []
        for prices in self.price_array.T:
            valid = prices[prices > 0]  # a price of 0 is missing data
            # the order of magnitude of the first price
            x = math.floor(np.log10(valid[0])) if len(valid) > 0 else 0
            action_norm_vector.append(10.0 ** (4 - x))

        self.action_norm_vector = np.asarray(action_norm_vector)
