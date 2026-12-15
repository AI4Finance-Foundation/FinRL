"""Polygon.io (Massive) stock bars for FinRL, fetched through WebRouter.

Polygon.io now operates as Massive; the API host and keys are unchanged. Bars
come from the aggregates endpoint (``/v2/aggs/ticker/...``) through
`WebRouter <https://github.com/Nimbleway/webrouter>`_'s ``call_data_api``,
which sends the request to ``api.polygon.io`` with your Polygon key.

Install the optional dependency with ``pip install "webrouter>=0.17"``
(Python 3.11 or newer). Pass ``api_key`` or set ``POLYGON_API_KEY``.
"""

from __future__ import annotations

import os
import re
from urllib.parse import parse_qsl
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from stockstats import StockDataFrame as Sdf

AGGREGATES_ENDPOINT = "polygon.stocks.aggregates"
MAX_LIMIT = 50000
NY = "America/New_York"

_TIMESPANS = {
    "min": "minute",
    "m": "minute",
    "minute": "minute",
    "h": "hour",
    "hour": "hour",
    "d": "day",
    "day": "day",
    "w": "week",
    "wk": "week",
    "week": "week",
}


def parse_time_interval(time_interval: str) -> tuple[int, str]:
    """Map FinRL intervals such as ``1D``, ``1d``, ``5Min`` or ``1H`` to Polygon's
    ``(multiplier, timespan)``."""
    match = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]+)\s*", time_interval or "")
    timespan = match and _TIMESPANS.get(match.group(2).lower())
    if not timespan:
        raise ValueError(
            f"Unsupported time_interval {time_interval!r} for Polygon; "
            "use e.g. '1D', '1H', '5Min' or '1W'."
        )
    return int(match.group(1)), timespan


class PolygonProcessor:
    """Downloads US stock OHLCV bars from Polygon.io (Massive) for FinRL."""

    def __init__(self, api_key: str | None = None, adjusted: bool = True, router=None):
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        self.adjusted = adjusted
        self._router = router

    @property
    def router(self):
        if self._router is None:
            try:
                from web_router import WebRouter
            except ImportError as exc:
                raise ImportError(
                    "The Polygon data source needs WebRouter: "
                    'pip install "webrouter>=0.17"'
                ) from exc
            if not self.api_key:
                raise ValueError(
                    "Polygon needs an API key: pass api_key or set POLYGON_API_KEY."
                )
            # use_environment=False: no other backend picks up keys from the
            # environment; only the Polygon key given here is used.
            self._router = WebRouter(
                use_environment=False,
                data_api_credentials={"polygon": {"api_key": self.api_key}},
            )
        return self._router

    def _fetch_bars(
        self, ticker: str, multiplier: int, timespan: str, start: str, end: str
    ) -> list[dict]:
        response = self.router.call_data_api(
            AGGREGATES_ENDPOINT,
            {
                "stocksTicker": ticker,
                "multiplier": multiplier,
                "timespan": timespan,
                "from": start,
                "to": end,
                "adjusted": str(self.adjusted).lower(),
                "sort": "asc",
                "limit": MAX_LIMIT,
            },
        )
        data = response.data or {}
        bars = list(data.get("results") or [])
        next_url = data.get("next_url")
        while next_url:
            # Polygon pages with a full next_url; follow it on the same host.
            parts = urlsplit(next_url)
            query = [(k, v) for k, v in parse_qsl(parts.query) if k != "apiKey"]
            data = self.router.data_api_request(
                "polygon", "GET", parts.path, query=query
            ).data
            data = data or {}
            bars.extend(data.get("results") or [])
            next_url = data.get("next_url")
        return bars

    def download_data(
        self,
        ticker_list: list[str],
        start_date: str,
        end_date: str,
        time_interval: str,
    ) -> pd.DataFrame:
        multiplier, timespan = parse_time_interval(time_interval)
        self.start = start_date
        self.end = end_date
        self.time_interval = time_interval

        frames = []
        for tic in ticker_list:
            bars = self._fetch_bars(tic, multiplier, timespan, start_date, end_date)
            if not bars:
                print(f"No Polygon data for {tic} between {start_date} and {end_date}.")
                continue
            frame = pd.DataFrame(bars)
            frame["tic"] = tic
            frames.append(frame)

        columns = ["timestamp", "open", "high", "low", "close", "volume", "tic"]
        if not frames:
            return pd.DataFrame(columns=columns)

        df = pd.concat(frames, ignore_index=True)
        df = df.rename(
            columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
        )
        # Polygon timestamps are epoch milliseconds (UTC); FinRL uses NY time.
        df["timestamp"] = (
            pd.to_datetime(df["t"], unit="ms", utc=True)
            .dt.tz_convert(NY)
            .dt.tz_localize(None)
        )
        df = df[columns].sort_values(["timestamp", "tic"]).reset_index(drop=True)
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align all tickers on the same timestamps; fill gaps with the previous
        close and zero volume."""
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.drop_duplicates(["timestamp", "tic"], keep="last")
        prices = ["open", "high", "low", "close"]
        full_index = pd.MultiIndex.from_product(
            [df["tic"].unique(), sorted(df["timestamp"].unique())],
            names=["tic", "timestamp"],
        )
        df = df.set_index(["tic", "timestamp"])[prices + ["volume"]]
        df = df.reindex(full_index).astype(float)
        df["close"] = df.groupby(level="tic")["close"].transform(
            lambda close: close.ffill().bfill()
        )
        for col in ["open", "high", "low"]:
            df[col] = df[col].fillna(df["close"])
        df["volume"] = df["volume"].fillna(0.0)
        df = df.reset_index()[["timestamp"] + prices + ["volume", "tic"]]
        return df.sort_values(["timestamp", "tic"]).reset_index(drop=True)

    def add_technical_indicator(
        self, data: pd.DataFrame, tech_indicator_list: list[str]
    ) -> pd.DataFrame:
        df = data.copy().sort_values(["tic", "timestamp"])
        frames = []
        for tic, group in df.groupby("tic", sort=False):
            stock = Sdf.retype(group.copy())
            for indicator in tech_indicator_list:
                group[indicator] = stock[indicator].values
            frames.append(group)
        df = pd.concat(frames)
        return df.sort_values(["timestamp", "tic"]).reset_index(drop=True)

    def add_vix(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add the VIXY ETF close (Polygon has no VIX index on the stocks API)."""
        vix = self.clean_data(
            self.download_data(["VIXY"], self.start, self.end, self.time_interval)
        )[["timestamp", "close"]].rename(columns={"close": "VIXY"})
        df = data.merge(vix, on="timestamp", how="left")
        df["VIXY"] = df["VIXY"].ffill().fillna(0.0)
        return df.sort_values(["timestamp", "tic"]).reset_index(drop=True)

    def add_vixor(self, data: pd.DataFrame) -> pd.DataFrame:
        return self.add_vix(data)

    def calculate_turbulence(
        self, data: pd.DataFrame, time_period: int = 252
    ) -> pd.DataFrame:
        returns = data.pivot(index="timestamp", columns="tic", values="close")
        returns = returns.pct_change()
        turbulence = np.zeros(len(returns))
        for i in range(time_period, len(returns)):
            hist = returns.iloc[i - time_period : i].dropna(axis=1)
            current = returns.iloc[i][hist.columns] - hist.mean()
            value = current.values @ np.linalg.pinv(hist.cov().values) @ current.values
            turbulence[i] = value if np.isfinite(value) and value > 0 else 0.0
        return pd.DataFrame({"timestamp": returns.index, "turbulence": turbulence})

    def add_turbulence(
        self, data: pd.DataFrame, time_period: int = 252
    ) -> pd.DataFrame:
        turbulence = self.calculate_turbulence(data, time_period=time_period)
        df = data.merge(turbulence, on="timestamp")
        return df.sort_values(["timestamp", "tic"]).reset_index(drop=True)

    def df_to_array(
        self, df: pd.DataFrame, tech_indicator_list: list[str], if_vix: bool
    ) -> list[np.ndarray]:
        df = df.sort_values(["timestamp", "tic"])
        tickers = df.tic.unique()
        price_array = np.column_stack(
            [df[df.tic == tic]["close"].values for tic in tickers]
        )
        tech_array = np.hstack(
            [df[df.tic == tic][tech_indicator_list].values for tic in tickers]
        )
        risk_col = "VIXY" if if_vix else "turbulence"
        turbulence_array = df[df.tic == tickers[0]][risk_col].values
        return price_array, tech_array, turbulence_array
