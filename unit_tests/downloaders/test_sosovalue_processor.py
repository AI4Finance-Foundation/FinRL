from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import requests

from finrl.meta.data_processor import DataProcessor


@pytest.fixture
def get(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(requests, "get", mock)
    return mock


@pytest.fixture
def processor():
    return DataProcessor("sosovalue", API_KEY="test-key")


def candle(day, price, **extra):
    return {
        "trade_date": day,
        "bar_start_at": f"{day}T00:00:00Z",
        "open": str(price),
        "high": str(price + 1),
        "low": str(price - 1),
        "close": str(price),
        "volume": "100.25",
        **extra,
    }


def page(*candles, cursor=None, **extra):
    response = Mock(status_code=200)
    response.json.return_value = {
        "code": 0,
        "data": {"candles": list(candles)},
        "pagination": {"next_cursor": cursor},
        **extra,
    }
    return response


def test_daily_pages_use_exchange_dates_and_skip_provisional(get, processor):
    get.side_effect = [
        page(candle("2025-01-03", 10), cursor="2025-01-06"),
        page(
            candle("2025-01-06", 12, volume="0"),
            candle("2025-01-07", 14, provisional=True),
        ),
    ]
    df = processor.download_data(["AAPL"], "2025-01-03", "2025-01-07", "1d")
    first, second = get.call_args_list
    assert first.args == (
        "https://openapi.sosovalue.com/openapi/v3/instruments/AAPL.US/candles",
    )
    assert first.kwargs["headers"] == {"x-soso-api-key": "test-key"}
    assert first.kwargs["allow_redirects"] is False
    assert first.kwargs["params"] == {
        "interval": "1d",
        "from": "2025-01-03",
        "to": "2025-01-07",
        "order": "asc",
        "limit": 2000,
        "adjust": "back",
        "adjust_scope": "split",
    }
    assert second.kwargs["params"] == {**first.kwargs["params"], "from": "2025-01-06"}
    assert df.columns.tolist() == [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "tic",
    ]
    assert df.timestamp.tolist() == [
        pd.Timestamp("2025-01-03"),
        pd.Timestamp("2025-01-06"),
    ]
    assert df.volume.tolist() == [100.25, 0]
    assert df.tic.tolist() == ["AAPL", "AAPL"]


def test_data_processor_training_arrays(get, processor):
    get.side_effect = [
        page(candle("2025-01-03", 30), candle("2025-01-06", 32)),
        page(
            candle("2025-01-02", 8), candle("2025-01-03", 10), candle("2025-01-06", 14)
        ),
        page(candle("2025-01-03", 20), candle("2025-01-06", 22)),
    ]
    raw = processor.download_data(["MSFT.US", "AAPL"], "2025-01-02", "2025-01-06", "1d")
    assert get.call_args_list[0].args[0].endswith("/MSFT.US/candles")
    data = processor.clean_data(raw)
    assert data.tic.tolist() == ["AAPL", "MSFT.US"] * 2
    data = processor.add_technical_indicator(data, ["close_2_sma"])
    prices, features, risk = processor.df_to_array(data, if_vix=False)
    np.testing.assert_array_equal(prices, [[10, 30], [14, 32]])
    np.testing.assert_array_equal(features, [[10, 30], [12, 31]])
    np.testing.assert_array_equal(risk, [0, 0])

    data = processor.add_vix(data)
    assert get.call_args.args[0].endswith("/VIXY.US/candles")
    _, _, risk = processor.df_to_array(data, if_vix=True)
    np.testing.assert_array_equal(risk, [20, 22])


def test_reject_invalid_input_before_request(get, processor):
    with pytest.raises(ValueError, match="API_KEY"):
        DataProcessor("sosovalue")
    with pytest.raises(ValueError, match="daily"):
        processor.download_data(["AAPL"], "2025-01-03", "2025-01-06", "1m")
    with pytest.raises(ValueError, match="US ticker"):
        processor.download_data(["../AAPL"], "2025-01-03", "2025-01-06", "1d")
    with pytest.raises(ValueError, match="Duplicate ticker"):
        processor.download_data(["AAPL", "AAPL.US"], "2025-01-03", "2025-01-06", "1d")
    with pytest.raises(ValueError, match="date range"):
        processor.download_data(["AAPL"], "2025-01-06", "2025-01-03", "1d")
    get.assert_not_called()


def test_turbulence_after_warmup(get, processor):
    dates = pd.bdate_range("2024-01-02", periods=260)
    get.return_value = page(
        *(candle(day.date().isoformat(), 10 + i % 7) for i, day in enumerate(dates))
    )
    data = processor.download_data(["AAPL"], "2024-01-02", "2024-12-31", "1d")
    _, features, risk = processor.df_to_array(data, if_vix=False)
    assert features.shape == (260, 0)
    assert not risk[:252].any()
    assert (risk[252:] > 0).any()


def test_quality_warnings_are_surfaced(get, processor):
    get.return_value = page(candle("2025-01-03", 10), warnings=["missing factor"])
    with pytest.warns(UserWarning, match="quality warnings for AAPL.US"):
        processor.download_data(["AAPL"], "2025-01-03", "2025-01-03", "1d")


@pytest.mark.parametrize(
    "response, message",
    [
        (page(cursor="2025-01-03"), "cursor"),
        (page(cursor="invalid"), "cursor"),
        (page(data={}), "Missing SoSoValue candles"),
        (page(candle("2025-01-03", 10, provisional=True)), "No finalized"),
        (page(candle("2025-01-03", 10, volume="nan")), "Invalid OHLCV"),
        (page(candle("2025-01-03", 10, high="8")), "Invalid OHLCV"),
        (page(candle("2025-01-03", 10, volume=None)), "Malformed"),
        (page(candle("2025-01-02", 10)), "Unexpected trading date"),
        (page(candle("2025-01-03", 10), candle("2025-01-03", 12)), "Duplicate"),
    ],
)
def test_reject_invalid_data(get, processor, response, message):
    get.return_value = response
    with pytest.raises(ValueError, match=message):
        processor.download_data(["AAPL"], "2025-01-03", "2025-01-03", "1d")
    get.assert_called_once()


@pytest.mark.parametrize(
    "response",
    [
        Mock(status_code=302),
        Mock(status_code=429),
        page(code=400003, message="test-key"),
        requests.Timeout("test-key"),
    ],
)
def test_request_failure_does_not_expose_key(get, processor, response):
    get.side_effect = [response]
    with pytest.raises(RuntimeError, match="SoSoValue") as error:
        processor.download_data(["AAPL"], "2025-01-03", "2025-01-03", "1d")
    assert "test-key" not in str(error.value)
    get.assert_called_once()
