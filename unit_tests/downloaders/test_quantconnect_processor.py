from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pandas as pd
import pytest


def _reload_quantconnect_module():
    import finrl.meta.data_processors.processor_quantconnect as module

    return importlib.reload(module)


def _make_history(symbols: list[str], periods: int = 3) -> pd.DataFrame:
    times = pd.date_range("2024-01-02", periods=periods, freq="B")
    frames = []
    for idx, symbol in enumerate(symbols):
        base = 100.0 * (idx + 1)
        closes = [base + float(i) for i in range(periods)]
        frames.append(
            pd.DataFrame(
                {
                    "open": closes,
                    "high": [c + 1.0 for c in closes],
                    "low": [c - 1.0 for c in closes],
                    "close": closes,
                    "volume": [1000.0 + 10.0 * i for i in range(periods)],
                    "extra": [999.0] * periods,
                },
                index=pd.MultiIndex.from_product(
                    [[symbol], times], names=["symbol", "time"]
                ),
            )
        )
    return pd.concat(frames)


def test_quantconnect_processor_imports_without_resolution_global():
    module = _reload_quantconnect_module()
    engineer = module.QuantConnectEngineer()
    assert isinstance(engineer, module.QuantConnectEngineer)


@pytest.mark.parametrize("injected", [False, True])
def test_data_fetch_uses_default_resolution(monkeypatch, injected):
    module = _reload_quantconnect_module()
    calls = []

    class FakeResolution:
        Daily = "Resolution.Daily"

    class FakeQuantBook:
        def __init__(self):
            self.Securities = types.SimpleNamespace(Keys=[])

        def AddEquity(self, stock):
            self.Securities.Keys.append(stock)

        def History(self, keys, start_time, end_time, resolution):
            calls.append((list(keys), start_time, end_time, resolution))
            return _make_history(list(keys), periods=2)

    if injected:
        monkeypatch.setattr(module, "QuantBook", FakeQuantBook, raising=False)
        monkeypatch.setattr(module, "Resolution", FakeResolution, raising=False)
    else:
        package = types.ModuleType("QuantConnect")
        package.Resolution = FakeResolution
        package.Research = types.ModuleType("QuantConnect.Research")
        package.Research.QuantBook = FakeQuantBook
        monkeypatch.setitem(sys.modules, "QuantConnect", package)
        monkeypatch.setitem(sys.modules, "QuantConnect.Research", package.Research)

    engineer = module.QuantConnectEngineer()
    history = engineer.data_fetch("2024-01-02", "2024-01-05", ["AAPL", "MSFT"])

    assert calls == [(["AAPL", "MSFT"], "2024-01-02", "2024-01-05", "Resolution.Daily")]
    assert history.shape == (4, 6)
    np.testing.assert_allclose(history.loc["AAPL"]["close"].to_numpy(), [100.0, 101.0])
    np.testing.assert_allclose(history.loc["MSFT"]["close"].to_numpy(), [200.0, 201.0])


def test_class_call_with_explicit_resolution(monkeypatch):
    module = _reload_quantconnect_module()
    book = types.SimpleNamespace(
        Securities=types.SimpleNamespace(Keys=["SPY"]),
        AddEquity=lambda stock: None,
        History=lambda keys, start, end, resolution: (list(keys), resolution),
    )
    monkeypatch.setattr(module, "QuantBook", lambda: book, raising=False)
    monkeypatch.setitem(sys.modules, "QuantConnect", None)
    result = module.QuantConnectEngineer.data_fetch(
        "2024-01-02", "2024-01-05", ["SPY"], resolution="Hour"
    )
    assert result == (["SPY"], "Hour")


def test_data_fetch_raises_import_error_when_quantbook_unavailable(monkeypatch):
    module = _reload_quantconnect_module()
    monkeypatch.delattr(module, "QuantBook", raising=False)
    monkeypatch.delattr(module, "Resolution", raising=False)
    monkeypatch.setitem(sys.modules, "QuantConnect.Research", None)

    engineer = module.QuantConnectEngineer()
    with pytest.raises(ImportError, match="QuantBook"):
        engineer.data_fetch("2024-01-02", "2024-01-05", ["SPY"])


def test_preprocess_stacks_ohlcv_in_stock_order():
    module = _reload_quantconnect_module()
    engineer = module.QuantConnectEngineer()
    history = _make_history(["AAPL", "MSFT"], periods=3)

    ary = engineer.preprocess(history, ["MSFT", "AAPL"])

    np.testing.assert_equal(
        ary, module.QuantConnectEngineer.preprocess(history, ["MSFT", "AAPL"])
    )
    assert ary.shape == (3, 10)
    np.testing.assert_allclose(
        ary[0],
        [200.0, 201.0, 199.0, 200.0, 1000.0, 100.0, 101.0, 99.0, 100.0, 1000.0],
    )
    np.testing.assert_allclose(
        ary[2],
        [202.0, 203.0, 201.0, 202.0, 1020.0, 102.0, 103.0, 101.0, 102.0, 1020.0],
    )


def test_preprocess_empty_stock_list_returns_empty_2d_array():
    module = _reload_quantconnect_module()
    engineer = module.QuantConnectEngineer()
    history = _make_history(["AAPL"], periods=2)

    ary = engineer.preprocess(history, [])

    assert ary.shape == (0, 0)


def test_preprocess_matches_each_symbols_bars_by_time():
    engineer = _reload_quantconnect_module().QuantConnectEngineer()
    pairs = ["AAPL", "MSFT"]
    history = _make_history(pairs)
    shuffled = history.iloc[[2, 0, 1, 3, 5, 4]]
    result = engineer.preprocess(shuffled, pairs)

    np.testing.assert_equal(result[:, 3], [100, 101, 102])
    np.testing.assert_equal(result[:, 8], [200, 201, 202])


@pytest.mark.parametrize("replacement", ["2024-01-05", "2024-01-03", None])
def test_preprocess_rejects_unequal_or_invalid_timestamps(replacement):
    engineer = _reload_quantconnect_module().QuantConnectEngineer()
    pairs = ["AAPL", "MSFT"]
    history = _make_history(pairs).reset_index()
    history.loc[5, "time"] = pd.Timestamp(replacement) if replacement else pd.NaT
    with pytest.raises(ValueError, match="timestamps"):
        engineer.preprocess(history.set_index(["symbol", "time"]), pairs)
