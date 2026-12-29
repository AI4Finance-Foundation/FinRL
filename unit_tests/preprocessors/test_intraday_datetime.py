from __future__ import annotations

import pandas as pd

from finrl.meta.preprocessor.preprocessors import FeatureEngineer


def test_datetime_bars_keep_each_minute_and_ticker():
    times = pd.date_range(
        "2025-03-10 09:30", periods=2, freq="min", tz="America/New_York"
    )
    bars = pd.DataFrame(
        {
            "datetime": [times[1], times[0], times[1], times[0]],
            "tic": ["B", "A", "A", "B"],
            "close": [24.0, 10.0, 11.0, 20.0],
        }
    )
    original = bars.copy()
    engineer = FeatureEngineer(use_technical_indicator=False, user_defined_feature=True)

    processed = engineer.preprocess_data(bars)

    pd.testing.assert_frame_equal(bars, original)
    assert processed["date"].tolist() == [times[0], times[0], times[1], times[1]]
    assert processed["tic"].tolist() == ["A", "B", "A", "B"]
    assert processed.index.tolist() == [0, 0, 1, 1]
    assert processed["daily_return"].iloc[2:].round(3).tolist() == [0.1, 0.2]


def test_date_still_takes_precedence_over_datetime():
    bars = pd.DataFrame(
        {
            "date": ["2025-01-02", "2025-01-03"],
            "datetime": [2, 1],
            "tic": ["A", "A"],
            "close": [10.0, 11.0],
        }
    )

    pd.testing.assert_frame_equal(FeatureEngineer().clean_data(bars), bars)
