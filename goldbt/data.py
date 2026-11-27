"""Data loading and resampling.

The loader is deliberately small and swappable: anything that returns a
UTC-indexed DataFrame with ``open, high, low, close, volume`` columns of
1-minute bars can feed the harness (e.g. a Hyperliquid candle loader later).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
_TIME_COLS = ["gmt time", "time (utc)", "local time", "timestamp", "datetime", "time", "date"]


class BarSource(Protocol):
    def load(self) -> pd.DataFrame:
        """Return 1-minute OHLCV bars indexed by UTC timestamp (bar open time)."""


def _parse_times(s: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if float(s.max()) > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(s, unit=unit, utc=True))
    s = s.astype(str).str.strip()
    sample = s.iloc[0]
    if re.match(r"^\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}\.\d+ GMT[+-]\d{4}$", sample):
        # Dukascopy "Local time" export, e.g. 02.01.2024 00:00:00.000 GMT+0200
        return pd.DatetimeIndex(pd.to_datetime(s, format="%d.%m.%Y %H:%M:%S.%f GMT%z", utc=True))
    if re.match(r"^\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}\.\d+$", sample):
        # Dukascopy "Gmt time" export, e.g. 02.01.2024 00:00:00.000
        return pd.DatetimeIndex(pd.to_datetime(s, format="%d.%m.%Y %H:%M:%S.%f", utc=True))
    if re.match(r"^\d{4}\.\d{2}\.\d{2} \d{2}:\d{2}(:\d{2})?$", sample):
        fmt = "%Y.%m.%d %H:%M:%S" if sample.count(":") == 2 else "%Y.%m.%d %H:%M"
        return pd.DatetimeIndex(pd.to_datetime(s, format=fmt, utc=True))
    return pd.DatetimeIndex(pd.to_datetime(s, utc=True))


def load_m1_csv(path: str | Path, drop_zero_volume: bool = True) -> pd.DataFrame:
    """Load a Dukascopy (website export or dukascopy-node) or generic OHLCV CSV."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    tcol = next((c for c in _TIME_COLS if c in df.columns), df.columns[0])
    idx = _parse_times(df[tcol])
    rename = {}
    for want in OHLCV:
        match = next((c for c in df.columns if c == want or c.startswith(want)), None)
        if match is None and want != "volume":
            raise ValueError(f"{path}: no '{want}' column (found {list(df.columns)})")
        if match is not None:
            rename[match] = want
    out = df[list(rename)].rename(columns=rename)
    out.index = idx
    out.index.name = "time"
    if "volume" not in out:
        out["volume"] = 1.0
    out = out[OHLCV].astype(float)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if drop_zero_volume:
        flat = (out["volume"] <= 0) & (out["high"] == out["low"])
        out = out[~flat]
    return out


class CSVSource:
    def __init__(self, path: str | Path, drop_zero_volume: bool = True,
                 start: str | None = None, end: str | None = None):
        self.path, self.drop_zero_volume, self.start, self.end = path, drop_zero_volume, start, end

    def load(self) -> pd.DataFrame:
        df = load_m1_csv(self.path, self.drop_zero_volume)
        if self.start:
            df = df[df.index >= pd.Timestamp(self.start, tz="UTC")]
        if self.end:
            df = df[df.index < pd.Timestamp(self.end, tz="UTC")]
        return df


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV bars; index = bar open time, empty bins dropped."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna(subset=["open"])


def tf_delta(rule: str) -> pd.Timedelta:
    return pd.Timedelta(pd.tseries.frequencies.to_offset(rule))


def load_news(path: str | Path, impact: str = "high") -> np.ndarray:
    """Return sorted UTC event times (int64 ns) for events of the given impact."""
    df = pd.read_csv(path, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    if "impact" in df.columns and impact:
        df = df[df["impact"].astype(str).str.lower() == impact.lower()]
    times = pd.to_datetime(df["datetime_utc"], utc=True)
    return np.sort(times.values.astype("datetime64[ns]").astype(np.int64))
