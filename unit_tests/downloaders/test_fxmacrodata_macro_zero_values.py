from __future__ import annotations

import json

import pandas as pd
import pytest

from finrl.meta.preprocessor.fxmacrodatadownloader import FXMacroDataMacroDownloader


class _StubResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_macro_announcements_preserve_zero_values_and_fallbacks(monkeypatch):
    payload = {
        "data": [
            {"date": "2026-01-01", "val": 0.0},
            {"date": "2026-01-02", "val": 0.0, "value": 2.5},
            {"date": "2026-01-03", "val": 0, "value": 3.5},
            {
                "date": "2026-01-04",
                "val": 0.0,
                "consensus": 0.0,
                "expected": 1.5,
            },
            {
                "date": "2026-01-05",
                "val": 1.0,
                "consensus": None,
                "expected": 0.0,
                "estimate": 2.0,
            },
            {
                "date": "2026-01-06",
                "val": "",
                "value": 4.25,
                "consensus": "",
                "expected": None,
                "estimate": 1.25,
            },
        ]
    }

    monkeypatch.setattr(
        "finrl.meta.preprocessor.fxmacrodatadownloader.urlopen",
        lambda request, timeout: _StubResponse(payload),
    )

    df = FXMacroDataMacroDownloader(
        currency="USD",
        indicator_list=["inflation"],
        start_date="2026-01-01",
        end_date="2026-01-31",
        api_key="api_key",
        base_url="https://example.com/v1",
    ).fetch_announcements()

    assert df["date"].tolist() == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
        "2026-01-05",
        "2026-01-06",
    ]
    assert df["value"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 1.0, 4.25])
    assert df["actual"].tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 1.0, 4.25])
    assert pd.isna(df.loc[0, "consensus"])
    assert pd.isna(df.loc[1, "consensus"])
    assert pd.isna(df.loc[2, "consensus"])
    assert df["consensus"].iloc[3:].tolist() == pytest.approx([0.0, 0.0, 1.25])
