from __future__ import annotations

import pandas as pd
import pytest

from finrl.meta.preprocessor.dow import add_dow_membership
from finrl.meta.preprocessor.dow import get_dow_constituents


def test_tz_aware_membership_uses_the_supplied_calendar_date():
    dates = pd.DatetimeIndex(
        ["2024-11-07 19:30", "2024-11-08 09:30"], tz="America/New_York"
    )
    data = pd.DataFrame({"date": dates, "tic": ["NVDA", "NVDA"]})

    annotated = add_dow_membership(data)

    assert annotated["is_member"].tolist() == [False, True]
    pd.testing.assert_series_equal(annotated["date"], data["date"])
    assert get_dow_constituents(dates[0]) == get_dow_constituents("2024-11-07")


def test_tz_aware_dates_obey_the_same_coverage_bounds():
    assert get_dow_constituents(
        pd.Timestamp("2026-03-20 23:59", tz="America/New_York")
    ) == get_dow_constituents("2026-03-20")
    with pytest.raises(ValueError, match="2014-01-01 through 2026-03-20"):
        get_dow_constituents(pd.Timestamp("2026-03-21", tz="UTC"))
