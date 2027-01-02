from __future__ import annotations

import json
import math
import os
from typing import List
from urllib.parse import urlencode
from urllib.request import build_opener
from urllib.request import HTTPRedirectHandler
from urllib.request import Request

import pandas as pd

DEFAULT_BASE_URL = "https://api.fxmacrodata.com/v1"
API_KEY_ENV_VARS = ("FXMACRODATA_API_KEY", "FXMD_API_KEY")
PAGE_LIMIT = 100
MAX_PAGES = 1000


class NoRedirectHandler(HTTPRedirectHandler):
    """Refuse redirects so the API key header is never sent to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def urlopen(request, timeout):
    # A 3xx response surfaces as urllib.error.HTTPError instead of being followed.
    return build_opener(NoRedirectHandler).open(request, timeout=timeout)


class FXMacroDataDownloader:
    """Provides methods for retrieving daily FX spot data from FXMacroData.

    Parameters
    ----------
    start_date : str
        Start date of the data in ``YYYY-MM-DD`` format.
    end_date : str
        End date of the data in ``YYYY-MM-DD`` format.
    ticker_list : list
        FX pairs such as ``EURUSD`` or ``EUR/USD``.
    api_key : str, optional
        FXMacroData API key. If omitted, ``FXMACRODATA_API_KEY`` and
        ``FXMD_API_KEY`` environment variables are checked.
    base_url : str
        FXMacroData API base URL.
    timeout : float
        HTTP timeout in seconds.
    """

    def __init__(
        self,
        start_date: str,
        end_date: str,
        ticker_list: list[str],
        api_key: str = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30,
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.ticker_list = ticker_list
        self.api_key = api_key or get_env_api_key()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_data(self) -> pd.DataFrame:
        """Fetches daily FX spot data from FXMacroData.

        Returns
        -------
        pd.DataFrame
            Columns: date, open, high, low, close, volume, tic, day.
            FX spot rates are mapped to OHLC using the same daily rate and
            ``volume`` is set to 0.
        """
        data_df = pd.DataFrame()
        failures = 0
        for ticker in self.ticker_list:
            base, quote = self._parse_pair(ticker)
            rows = self._request_rows(base, quote)
            temp_df = self._rows_to_dataframe(ticker, rows)
            if len(temp_df) > 0:
                data_df = pd.concat([data_df, temp_df], axis=0)
            else:
                failures += 1

        if failures == len(self.ticker_list):
            raise ValueError("no data is fetched.")

        data_df = data_df.dropna().reset_index(drop=True)
        data_df = data_df.sort_values(by=["date", "tic"]).reset_index(drop=True)
        print("Shape of DataFrame: ", data_df.shape)
        return data_df

    @staticmethod
    def _parse_pair(ticker: str):
        pair = ticker.strip().upper()
        if pair.endswith("=X"):
            pair = pair[:-2]
        pair = pair.replace("/", "").replace("-", "").replace("_", "")
        if len(pair) != 6 or not pair.isalpha():
            raise ValueError(
                "FXMacroData tickers must be currency pairs such as "
                "'EURUSD' or 'EUR/USD'."
            )
        return pair[:3].lower(), pair[3:].lower()

    def _request_rows(self, base: str, quote: str):
        return request_rows(
            self.base_url,
            f"forex/{base}/{quote}",
            {"start_date": self.start_date, "end_date": self.end_date},
            self.api_key,
            self.timeout,
        )

    @staticmethod
    def _rows_to_dataframe(ticker: str, rows: list) -> pd.DataFrame:
        data = []
        for row in rows:
            date = row.get("date")
            rate = FXMacroDataDownloader._get_rate(row)
            if date is None or rate is None:
                continue
            data.append(
                {
                    "date": pd.to_datetime(date),
                    "open": rate,
                    "high": rate,
                    "low": rate,
                    "close": rate,
                    "volume": 0.0,
                    "tic": ticker,
                }
            )
        if not data:
            return pd.DataFrame(
                columns=[
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "tic",
                    "day",
                ]
            )
        data_df = pd.DataFrame(data)
        data_df["day"] = data_df["date"].dt.dayofweek
        data_df["date"] = data_df.date.apply(lambda x: x.strftime("%Y-%m-%d"))
        return data_df

    @staticmethod
    def _get_rate(row: dict):
        for key in ("val", "value", "close", "rate"):
            value = row.get(key)
            if value is not None:
                return number(value)
        return None


class FXMacroDataMacroDownloader:
    """Download macro announcements, release calendars, and forecast groups."""

    def __init__(
        self,
        currency: str,
        indicator_list: list[str] = None,
        start_date: str = None,
        end_date: str = None,
        api_key: str = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30,
    ):
        self.currency = currency.lower()
        self.indicator_list = [
            indicator.lower() for indicator in (indicator_list or [])
        ]
        self.start_date = start_date
        self.end_date = end_date
        self.api_key = api_key or get_env_api_key()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_catalogue(self, include_coverage: bool = True) -> dict:
        payload = request_json(
            self.base_url,
            f"data_catalogue/{self.currency}",
            {"include_coverage": str(include_coverage).lower()},
            self.api_key,
            self.timeout,
        )
        if not isinstance(payload, dict) or (
            "detail" in payload and "data" not in payload
        ):
            raise ValueError(response_error(payload))
        return payload

    def fetch_announcements(self) -> pd.DataFrame:
        frames = []
        for indicator in self.indicator_list:
            rows = request_rows(
                self.base_url,
                f"announcements/{self.currency}/{indicator}",
                self._date_params(),
                self.api_key,
                self.timeout,
            )
            frames.append(self._rows_to_frame(indicator, rows, "announcements"))
        return concat_frames(frames)

    def fetch_calendar(self) -> pd.DataFrame:
        indicators = self.indicator_list or [None]
        frames = []
        for indicator in indicators:
            params = self._date_params()
            if indicator:
                params["indicator"] = indicator
            rows = request_rows(
                self.base_url,
                f"calendar/{self.currency}",
                params,
                self.api_key,
                self.timeout,
            )
            frames.append(self._rows_to_frame(indicator, rows, "calendar"))
        return concat_frames(frames)

    def fetch_predictions(self) -> pd.DataFrame:
        frames = []
        for indicator in self.indicator_list:
            rows = request_rows(
                self.base_url,
                f"predictions/{self.currency}/{indicator}",
                self._date_params(),
                self.api_key,
                self.timeout,
            )
            frames.append(self._rows_to_frame(indicator, rows, "predictions"))
        return concat_frames(frames)

    def _date_params(self) -> dict:
        return {"start_date": self.start_date, "end_date": self.end_date}

    @staticmethod
    def _first_number(row: dict, *keys):
        for key in keys:
            parsed = number(row.get(key))
            if parsed is not None:
                return parsed
        return None

    def _rows_to_frame(self, indicator: str, rows: list, dataset: str) -> pd.DataFrame:
        data = []
        for row in rows:
            release = indicator or row.get("release") or row.get("indicator")
            date = row.get("date") or row.get("release_date")
            if date is None:
                continue
            prediction, prediction_count = prediction_summary(row)
            actual = number(row.get("actual"))
            value = self._first_number(row, "val", "value")
            if value is None:
                value = actual
            data.append(
                {
                    "date": pd.to_datetime(date),
                    "currency": self.currency,
                    "indicator": release,
                    "dataset": dataset,
                    "announcement_datetime": int(row.get("announcement_datetime") or 0),
                    "value": value,
                    "actual": actual if actual is not None else value,
                    "previous": number(row.get("previous")),
                    "revised_previous": number(row.get("revised_previous")),
                    "consensus": self._first_number(
                        row, "consensus", "expected", "estimate"
                    ),
                    "forecast": number(row.get("forecast")),
                    "surprise": number(row.get("surprise")),
                    "surprise_zscore": number(row.get("surprise_zscore")),
                    "prediction": prediction,
                    "prediction_count": prediction_count,
                    "is_future": bool(
                        row.get("announcement_timing") == "future"
                        or row.get("actual_available") is False
                    ),
                    "source": row.get("source"),
                    "announcement_id": row.get("announcement_id"),
                }
            )
        if not data:
            return empty_macro_frame()
        frame = pd.DataFrame(data)
        frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
        return frame.sort_values(["date", "currency", "indicator"]).reset_index(
            drop=True
        )


def request_json(base_url: str, path: str, params: dict, api_key: str, timeout: float):
    query = urlencode(
        {key: value for key, value in params.items() if value is not None}
    )
    url = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
    if query:
        url = f"{url}?{query}"
    request = Request(url)
    api_key = clean_api_key(api_key)
    if api_key:
        request.add_header("X-API-Key", api_key)
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError:
        raise ValueError(
            f"FXMacroData returned a non-JSON response for {path}."
        ) from None


def request_rows(base_url: str, path: str, params: dict, api_key: str, timeout: float):
    """Fetch every row in the window.

    List endpoints return at most 100 rows per request (20 by default), so
    follow ``pagination.next_offset`` until ``has_more`` is false.
    """
    rows = []
    offset = 0
    for _ in range(MAX_PAGES):
        page_params = dict(params, limit=PAGE_LIMIT, offset=offset)
        payload = request_json(base_url, path, page_params, api_key, timeout)
        if isinstance(payload, list):
            return rows + [row for row in payload if isinstance(row, dict)]
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise ValueError(response_error(payload))
        if not data:
            break
        rows.extend(row for row in data if isinstance(row, dict))
        pagination = payload.get("pagination")
        if not isinstance(pagination, dict) or not pagination.get("has_more"):
            break
        next_offset = pagination.get("next_offset")
        if next_offset is None:
            next_offset = offset + len(data)
        if not isinstance(next_offset, int) or next_offset <= offset:
            break
        offset = next_offset
    return rows


def clean_api_key(api_key):
    if not api_key:
        return None
    api_key = api_key.strip()
    if any(not "!" <= char <= "~" for char in api_key):
        # Never echo the key: http.client would put it in its error message.
        raise ValueError(
            "FXMacroData API key contains whitespace or other invalid characters."
        )
    return api_key or None


def response_error(payload) -> str:
    message = "FXMacroData returned an unexpected response"
    if isinstance(payload, dict) and isinstance(payload.get("detail"), str):
        return f"{message}: {payload['detail']}"
    return f"{message}: expected a JSON object with a 'data' list."


def get_env_api_key():
    for name in API_KEY_ENV_VARS:
        api_key = os.getenv(name)
        if api_key:
            return api_key
    return None


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def prediction_summary(row: dict):
    predictions = row.get("predictions")
    if isinstance(predictions, list) and predictions:
        return number(predictions[0].get("predicted_value")), len(predictions)
    for key in ("forecast_prediction", "consensus_prediction"):
        prediction = row.get(key)
        if isinstance(prediction, dict):
            return number(prediction.get("predicted_value")), 1
    return None, 0


def empty_macro_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "date",
            "currency",
            "indicator",
            "dataset",
            "announcement_datetime",
            "value",
            "actual",
            "previous",
            "revised_previous",
            "consensus",
            "forecast",
            "surprise",
            "surprise_zscore",
            "prediction",
            "prediction_count",
            "is_future",
            "source",
            "announcement_id",
        ]
    )


def concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return empty_macro_frame()
    return pd.concat(frames, ignore_index=True)
