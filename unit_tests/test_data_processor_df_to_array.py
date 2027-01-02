from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.meta.data_processor import DataProcessor


def test_df_to_array_handles_readonly_fxmacrodata_tech_array():
    dp = DataProcessor("fxmacrodata")
    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-02", periods=5, freq="B"),
            "open": [1.10, 1.11, 1.12, 1.115, 1.13],
            "high": [1.12, 1.13, 1.14, 1.135, 1.15],
            "low": [1.09, 1.10, 1.11, 1.105, 1.12],
            "close": [1.105, 1.115, 1.125, 1.120, 1.135],
            "volume": [0.0] * 5,
            "tic": "EURUSD",
        }
    )
    cleaned = dp.clean_data(raw)
    featured = dp.add_technical_indicator(cleaned, ["macd"])
    enriched = dp.add_vix(featured)

    price_array, tech_array, turbulence_array = dp.df_to_array(enriched, if_vix=True)

    np.testing.assert_allclose(price_array.ravel(), raw["close"].to_numpy())
    np.testing.assert_allclose(tech_array.ravel(), featured["macd"].to_numpy())
    np.testing.assert_array_equal(turbulence_array, np.zeros(5))
    assert tech_array.flags.writeable


def test_df_to_array_sanitizes_nonfinite_without_mutating_source():
    dp = DataProcessor("fxmacrodata")
    dp.tech_indicator_list = ["macd", "rsi"]
    backing = np.array(
        [[0.25, np.nan], [np.inf, 55.0], [-np.inf, 60.0]],
        dtype=np.float32,
    )

    dp.processor.df_to_array = lambda df, indicators, if_vix: (
        np.array([[1.1], [1.2], [1.3]]),
        backing,
        np.array([0.0, 0.0, 0.0]),
    )

    _, tech_array, _ = dp.df_to_array(pd.DataFrame(), if_vix=True)

    assert tech_array.dtype == np.float32
    np.testing.assert_allclose(
        tech_array,
        [[0.25, 0.0], [0.0, 55.0], [0.0, 60.0]],
    )
    np.testing.assert_array_equal(
        backing,
        [[0.25, np.nan], [np.inf, 55.0], [-np.inf, 60.0]],
    )


def test_df_to_array_sanitizes_object_none_values():
    dp = DataProcessor("fxmacrodata")
    dp.tech_indicator_list = ["macd", "rsi"]
    obj_tech = np.array([[0.1, None, float("inf"), pd.NA]], dtype=object)
    obj_tech.flags.writeable = False

    dp.processor.df_to_array = lambda df, indicators, if_vix: (
        np.array([[1.1]]),
        obj_tech,
        np.array([0.0]),
    )

    _, tech_array, _ = dp.df_to_array(pd.DataFrame(), if_vix=True)

    np.testing.assert_allclose(tech_array, [[0.1, 0.0, 0.0, 0.0]])
