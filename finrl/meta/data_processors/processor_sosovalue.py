from __future__ import annotations

import re
import warnings
from datetime import date

import numpy as np
import pandas as pd
import requests
from stockstats import StockDataFrame

from finrl.meta.preprocessor.preprocessors import FeatureEngineer


class SoSoValueProcessor:
    """Finalized, split-adjusted daily bars for US equities and ETFs."""

    _BASE_URL = "https://openapi.sosovalue.com/openapi/v3/instruments"
    _FIELDS = ["open", "high", "low", "close", "volume"]

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("SoSoValue requires an API_KEY.")
        self._api_key = api_key

    def _get_page(self, ref: str, params: dict) -> dict:
        try:
            response = requests.get(
                f"{self._BASE_URL}/{ref}/candles",
                headers={"x-soso-api-key": self._api_key},
                params=params,
                timeout=30,
                allow_redirects=False,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"SoSoValue returned HTTP {response.status_code} for {ref}."
                )
            page = response.json()
        except (requests.RequestException, ValueError):
            # Do not expose request headers or the response body in exceptions.
            raise RuntimeError(
                f"Could not fetch SoSoValue candles for {ref}."
            ) from None

        if not isinstance(page, dict) or page.get("code") not in (0, "0"):
            raise RuntimeError(f"SoSoValue API error for {ref}.")
        if page.get("warnings"):
            warnings.warn(
                f"SoSoValue reported data quality warnings for {ref}. "
                "Check coverage and adjustment factors before training.",
                stacklevel=3,
            )
        return page

    def _daily_bars(self, ref: str, start: date, end: date):
        while start <= end:
            page = self._get_page(
                ref,
                {
                    "interval": "1d",
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                    "order": "asc",
                    "limit": 2000,
                    "adjust": "back",
                    "adjust_scope": "split",
                },
            )
            data = page.get("data")
            candles = data.get("candles") if isinstance(data, dict) else None
            if not isinstance(candles, list):
                raise ValueError(f"Missing SoSoValue candles for {ref}.")
            for bar in candles:
                if not isinstance(bar, dict):
                    raise ValueError(f"Malformed SoSoValue candle for {ref}.")
                if bar.get("provisional"):
                    continue
                # bar_start_at is a UTC anchor, not the exchange session date.
                try:
                    session = date.fromisoformat(bar["trade_date"])
                    prices = [float(bar[field]) for field in self._FIELDS]
                except (KeyError, TypeError, ValueError):
                    raise ValueError(f"Malformed SoSoValue candle for {ref}.") from None
                if not start <= session <= end:
                    raise ValueError(f"Unexpected trading date for {ref}.")
                yield (session, *prices)

            pagination = page.get("pagination") or {}
            if not isinstance(pagination, dict):
                raise ValueError(f"Invalid SoSoValue pagination for {ref}.")
            cursor = pagination.get("next_cursor")
            if not cursor:
                break
            # The daily range is inclusive. The API already advances the cursor.
            try:
                next_start = date.fromisoformat(cursor)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid SoSoValue cursor for {ref}.") from None
            if next_start <= start:
                raise ValueError(f"Non-advancing SoSoValue cursor for {ref}.")
            start = next_start

    def download_data(
        self, ticker_list: list[str], start_date: str, end_date: str, time_interval: str
    ) -> pd.DataFrame:
        """Download finalized sessions in [start_date, end_date], retaining input tickers."""
        if time_interval not in ("1d", "1day"):
            raise ValueError("SoSoValue supports daily data only.")
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
        if start > end or not ticker_list or isinstance(ticker_list, str):
            raise ValueError("Provide tickers and a valid date range.")
        symbols = {}
        for ticker in ticker_list:
            ref = ticker.upper()
            if not ref.endswith(".US"):
                ref += ".US"
            if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:[.-][A-Z])?\.US", ref):
                raise ValueError("Expected a US ticker such as AAPL or AAPL.US.")
            if ref in symbols:
                raise ValueError(f"Duplicate ticker for {ref}.")
            symbols[ref] = ticker

        frames = []
        for ref, ticker in symbols.items():
            df = pd.DataFrame(
                self._daily_bars(ref, start, end),
                columns=["timestamp", *self._FIELDS],
            )
            if df.empty:
                raise ValueError(f"No finalized candles for {ref}.")
            if (
                not np.isfinite(df[self._FIELDS]).all().all()
                or (df.volume < 0).any()
                or (df.low <= 0).any()
                or not df.open.between(df.low, df.high).all()
                or not df.close.between(df.low, df.high).all()
            ):
                raise ValueError(f"Invalid OHLCV for {ref}.")
            df["tic"] = ticker
            frames.append(df)

        result = pd.concat(frames, ignore_index=True)
        result["timestamp"] = pd.to_datetime(result["timestamp"])
        if result.duplicated(["timestamp", "tic"]).any():
            raise ValueError("Duplicate daily candles.")
        return result.sort_values(["timestamp", "tic"], ignore_index=True)

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only common sessions so no future price fills a missing observation."""
        counts = df.groupby("timestamp")["tic"].transform("nunique")
        panel = df[counts == df["tic"].nunique()]
        if panel.empty:
            raise ValueError("No common trading sessions across tickers.")
        return panel.sort_values(["timestamp", "tic"], ignore_index=True)

    def add_technical_indicator(self, df, tech_indicator_list):
        df = df.copy()
        for _, group in df.groupby("tic"):
            stock = StockDataFrame.retype(group.copy())
            for indicator in tech_indicator_list:
                df.loc[group.index, indicator] = stock[indicator].to_numpy()
        return df

    def add_vix(self, df):
        """Use the same VIXY proxy as the Yahoo Finance processor."""
        start = df.timestamp.min().date().isoformat()
        end = df.timestamp.max().date().isoformat()
        vix = self.download_data(["VIXY"], start, end, "1d")
        data = df.assign(VIXY=df.timestamp.map(vix.set_index("timestamp").close))
        if data.VIXY.isna().any():
            raise ValueError("Missing VIXY prices for one or more sessions.")
        return data

    def add_turbulence(self, df):
        # FinRL's rolling covariance uses a 252-session warm-up.
        if df.timestamp.nunique() <= 252:
            return df.assign(turbulence=0.0)
        data = FeatureEngineer().add_turbulence(
            df.rename(columns={"timestamp": "date"})
        )
        return data.rename(columns={"date": "timestamp"})

    def df_to_array(self, df, tech_indicator_list, if_vix):
        data = self.clean_data(df)
        if not if_vix and "turbulence" not in data:
            data = self.add_turbulence(data)
        sessions = data.timestamp.nunique()
        prices = data.close.to_numpy().reshape(sessions, -1)
        features = data[tech_indicator_list or []].to_numpy(dtype=float, copy=True)
        risk = data.drop_duplicates("timestamp")["VIXY" if if_vix else "turbulence"]
        return prices, features.reshape(sessions, -1), risk.to_numpy()
