from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from finrl.plot import plot_return


@pytest.mark.parametrize(
    "start, end, expected_dates, expected_returns",
    [
        (None, "2025-01-07", ["2025-01-06", "2025-01-07"], [0.0, 0.1]),
        ("2025-01-07", None, ["2025-01-07", "2025-01-08"], [0.0, -0.1]),
    ],
)
def test_one_sided_return_window(start, end, expected_dates, expected_returns):
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "strategy": [100.0, 110.0, 99.0],
        }
    )
    original = data.copy()
    with patch("finrl.plot.plot_result") as plot:
        plot_return(
            data,
            "date",
            True,
            if_transfer_date=False,
            select_start_date=start,
            select_end_date=end,
        )
    result = plot.call_args[1]["result"]
    assert result["date"].tolist() == expected_dates
    assert result["strategy"].tolist() == pytest.approx(expected_returns)
    pd.testing.assert_frame_equal(data, original)


def test_return_window_uses_dates_instead_of_integer_index_labels():
    data = pd.DataFrame(
        {"day": ["2025-01-06", "2025-01-07"], "strategy": [100.0, 110.0]},
        index=[4, 7],
    )
    with patch("finrl.plot.plot_result") as plot:
        plot_return(data, "day", True)
    result = plot.call_args[1]["result"]
    assert result["day"].tolist() == ["01/06/2025", "01/07/2025"]
    assert result["strategy"].tolist() == pytest.approx([0.0, 0.1])


def test_two_sided_interval_keeps_precomputed_returns():
    data = pd.DataFrame(
        {
            "date": ["2025-01-06", "2025-01-07", "2025-01-08"],
            "strategy": [0.05, -0.02, 0.10],
        }
    )
    with patch("finrl.plot.plot_result") as plot:
        plot_return(
            data,
            "date",
            False,
            select_start_date="2025-01-07",
            select_end_date="2025-01-08",
        )
    result = plot.call_args[1]["result"]
    assert result["date"].tolist() == ["01/07/2025", "01/08/2025"]
    assert result["strategy"].tolist() == pytest.approx([-0.02, 0.10])
