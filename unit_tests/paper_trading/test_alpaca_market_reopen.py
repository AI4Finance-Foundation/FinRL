"""Regression tests for PaperTradingAlpaca.run waiting for market reopen after close."""

from __future__ import annotations

import datetime
import types

import pytest

from finrl.meta.paper_trading import alpaca as pt_alpaca


class _SimulatedOvernightMarket:
    def __init__(self, overnight_wait_ticks: int = 3) -> None:
        self.day1_open = datetime.datetime(2024, 7, 8, 13, 30, 0)
        self.day1_close = datetime.datetime(2024, 7, 8, 20, 0, 0)
        self.day2_open = datetime.datetime(2024, 7, 9, 13, 30, 0)
        self.day2_close = datetime.datetime(2024, 7, 9, 20, 0, 0)
        # 1 minute before Day 1 close so run() enters the close-liquidation branch.
        self.now = datetime.datetime(2024, 7, 8, 19, 59, 0)

        self.overnight_wait_ticks = overnight_wait_ticks
        self.wait_ticks_elapsed = 0
        self.positions = [types.SimpleNamespace(symbol="AAPL", qty="10", side="long")]
        self.orders: list[tuple[str, datetime.datetime, bool]] = []
        self.trade_timestamps: list[tuple[datetime.datetime, bool]] = []
        self.total_sleep_seconds = 0.0
        self.stop_requested = False

    def is_open(self) -> bool:
        return (
            self.day1_open <= self.now < self.day1_close
            or self.day2_open <= self.now < self.day2_close
        )

    def get_clock(self):
        if self.now < self.day1_close:
            next_open, next_close = self.day1_open, self.day1_close
        else:
            next_open, next_close = self.day2_open, self.day2_close
        return types.SimpleNamespace(
            timestamp=self.now,
            is_open=self.is_open(),
            next_open=next_open,
            next_close=next_close,
        )

    def list_orders(self, status: str = "open"):
        return []

    def cancel_order(self, order_id):
        pass

    def list_positions(self):
        return list(self.positions)

    def get_account(self):
        return types.SimpleNamespace(cash="10000.0", last_equity="10000.0")

    def submit_order(self, symbol, qty, side, order_type, time_in_force):
        self.orders.append((f"{qty} {symbol} {side}", self.now, self.is_open()))
        self.positions = []

    def advance(self, seconds: float) -> None:
        self.total_sleep_seconds += float(seconds)
        if seconds == 60.0 and self.wait_ticks_elapsed < self.overnight_wait_ticks:
            self.wait_ticks_elapsed += 1
            if self.wait_ticks_elapsed == self.overnight_wait_ticks:
                self.now = self.day2_open
            else:
                self.now += datetime.timedelta(minutes=60)
        else:
            self.now += datetime.timedelta(seconds=seconds)
        if self.stop_requested:
            raise StopIteration


def _build_trader(monkeypatch, market: _SimulatedOvernightMarket):
    monkeypatch.setattr(
        "stable_baselines3.PPO.load", lambda path: types.SimpleNamespace()
    )
    monkeypatch.setattr(pt_alpaca.tradeapi, "REST", lambda *args, **kwargs: market)
    monkeypatch.setattr(pt_alpaca.time, "sleep", market.advance)

    trader = pt_alpaca.PaperTradingAlpaca(
        ticker_list=["AAPL"],
        time_interval="1Min",
        drl_lib="stable_baselines3",
        agent="ppo",
        cwd="stub",
        net_dim=16,
        state_dim=7,
        action_dim=1,
        API_KEY="stub",
        API_SECRET="stub",
        API_BASE_URL="https://paper-api.alpaca.markets",
        tech_indicator_list=["close_2_sma"],
    )

    def _fake_trade():
        open_now = market.is_open()
        market.trade_timestamps.append((market.now, open_now))
        if not open_now or market.now == market.day2_open:
            market.stop_requested = True
        return []

    trader.trade = _fake_trade
    return trader


def test_run_waits_for_next_market_open_after_closing_liquidation(monkeypatch):
    market = _SimulatedOvernightMarket(overnight_wait_ticks=3)
    trader = _build_trader(monkeypatch, market)

    with pytest.raises(StopIteration):
        trader.run()

    # Liquidated AAPL before Day 1 close while market was open.
    assert market.orders == [
        ("10 AAPL sell", datetime.datetime(2024, 7, 8, 19, 59, 0), True)
    ]
    # Every trade() call must occur while the market is open (none at 20:14 after close).
    assert all(is_open for _, is_open in market.trade_timestamps)
    assert market.trade_timestamps == [(datetime.datetime(2024, 7, 9, 13, 30, 0), True)]
    # 15 min post-close sleep (900s) + 3 overnight wait polls (3 * 60s)
    # + 1 post-trade interval sleep (60s) on Day 2 = 1140s.
    assert market.total_sleep_seconds == 1140.0


def test_run_waits_when_trade_interval_crosses_close(monkeypatch):
    market = _SimulatedOvernightMarket()
    market.now = market.day1_close - datetime.timedelta(minutes=3)
    trader = _build_trader(monkeypatch, market)
    trader.time_interval = 300

    with pytest.raises(StopIteration):
        trader.run()

    assert market.trade_timestamps == [
        (market.day1_close - datetime.timedelta(minutes=3), True),
        (market.day2_open, True),
    ]
