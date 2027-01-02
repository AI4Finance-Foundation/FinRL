from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finrl.meta.data_processors.processor_fxmacrodata import FXMacroDataProcessor


def _sample_macro() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2026-05-31"],
            "currency": ["usd"],
            "indicator": ["inflation"],
            "value": [4.2],
            "actual": [4.2],
            "consensus": [3.9],
            "forecast": [4.0],
            "surprise": [0.3],
            "prediction": [4.1],
            "announcement_datetime": [1780185600],
        }
    )


def test_add_macro_features_fills_chronologically_on_descending_dates():
    proc = FXMacroDataProcessor()
    price_desc = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-06-02", "2026-06-01", "2026-05-31", "2026-05-30"]
            ),
            "tic": ["EURUSD"] * 4,
            "close": [1.3, 1.25, 1.2, 1.1],
        }
    )

    result = proc.add_macro_features(price_desc, _sample_macro())

    assert result["timestamp"].tolist() == price_desc["timestamp"].tolist()
    assert result["macro_usd_inflation_event"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert pd.isna(result.loc[3, "macro_usd_inflation_value"])
    assert result.loc[0:2, "macro_usd_inflation_value"].tolist() == pytest.approx(
        [4.2, 4.2, 4.2]
    )


def test_add_macro_features_fills_chronologically_across_unsorted_tickers():
    proc = FXMacroDataProcessor()
    macro = pd.DataFrame(
        {
            "date": ["2026-05-31", "2026-06-01"],
            "currency": ["usd", "usd"],
            "indicator": ["inflation", "inflation"],
            "value": [4.2, 4.5],
            "actual": [4.2, 4.5],
            "consensus": [3.9, 4.2],
            "forecast": [4.0, 4.3],
            "surprise": [0.3, 0.3],
            "prediction": [4.1, 4.4],
            "announcement_datetime": [1780185600, 1780272000],
        }
    )
    price_unsorted = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-06-02",
                    "2026-05-30",
                    "2026-06-01",
                    "2026-06-02",
                    "2026-05-31",
                    "2026-05-30",
                ]
            ),
            "tic": ["EURUSD", "EURUSD", "EURUSD", "GBPUSD", "GBPUSD", "GBPUSD"],
            "close": [1.3, 1.1, 1.25, 1.35, 1.28, 1.26],
        },
        index=[2, 0, 1, 0, 1, 0],
    )

    result = proc.add_macro_features(price_unsorted, macro)

    assert result["tic"].tolist() == price_unsorted["tic"].tolist()
    assert result["timestamp"].tolist() == price_unsorted["timestamp"].tolist()
    assert result["macro_usd_inflation_value"].tolist() == pytest.approx(
        [4.5, np.nan, 4.5, 4.2, 4.2, np.nan], nan_ok=True
    )


def test_add_macro_features_fills_chronologically_without_tic_column():
    proc = FXMacroDataProcessor()
    price_desc = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-06-01", "2026-05-31", "2026-05-30"]),
            "close": [1.25, 1.2, 1.1],
        }
    )

    result = proc.add_macro_features(price_desc, _sample_macro())

    assert result["macro_usd_inflation_value"].iloc[:2].tolist() == pytest.approx(
        [4.2, 4.2]
    )
    assert pd.isna(result.loc[2, "macro_usd_inflation_value"])


@pytest.mark.parametrize(
    "timestamps,expected_values",
    [
        (
            pd.to_datetime(["2026-05-30", "2026-05-31", "2026-06-01"], utc=True),
            [np.nan, 4.2, 4.2],
        ),
        (
            pd.to_datetime(
                [
                    "2026-05-30 16:00:00-04:00",
                    "2026-05-31 09:30:00-04:00",
                    "2026-06-01 09:30:00-04:00",
                ]
            ),
            [np.nan, 4.2, 4.2],
        ),
    ],
)
def test_add_macro_features_accepts_timezone_aware_timestamps(
    timestamps, expected_values
):
    proc = FXMacroDataProcessor()
    price_tz = pd.DataFrame(
        {
            "timestamp": timestamps,
            "tic": ["EURUSD"] * 3,
            "close": [1.1, 1.2, 1.3],
        }
    )

    result = proc.add_macro_features(price_tz, _sample_macro())

    assert result["macro_usd_inflation_event"].tolist() == [0.0, 1.0, 0.0]
    assert result["macro_usd_inflation_value"].tolist() == pytest.approx(
        expected_values, nan_ok=True
    )
