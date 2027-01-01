from __future__ import annotations

import numpy as np


class QuantConnectEngineer:
    def __init__(self):
        pass

    @staticmethod
    def data_fetch(start_time, end_time, stock_list, resolution=None):
        book = globals().get("QuantBook")
        if book is None:
            try:
                from QuantConnect.Research import QuantBook as book
            except ImportError as exc:
                raise ImportError("Fetching history requires QuantBook.") from exc

        if resolution is None:
            resolutions = globals().get("Resolution")
            if resolutions is None:
                from QuantConnect import Resolution as resolutions
            resolution = resolutions.Daily

        qb = book()
        for stock in stock_list:
            qb.AddEquity(stock)
        history = qb.History(qb.Securities.Keys, start_time, end_time, resolution)
        return history

    @staticmethod
    def preprocess(df, stock_list):
        df = df[["open", "high", "low", "close", "volume"]]
        frames = [df.loc[stock].sort_index() for stock in stock_list]
        if not frames:
            return np.empty((0, 0))
        times = frames[0].index
        if (
            times.hasnans
            or not times.is_unique
            or any(not frame.index.equals(times) for frame in frames[1:])
        ):
            raise ValueError(
                "History timestamps must be unique and match across symbols."
            )
        return np.hstack([frame.to_numpy() for frame in frames])
