"""Synthetic XAUUSD-like 1-minute bars, for tests and smoke runs ONLY.

Results on this data say nothing about any strategy's real edge. The file
is written in Dukascopy's "Gmt time" CSV export format so it also exercises
the real loader.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_m1(days: int = 120, start: str = "2024-01-01", seed: int = 7,
            price: float = 2000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 1440, freq="1min", tz="UTC")
    idx = idx[idx.dayofweek < 5]                 # no weekend bars
    n = len(idx)
    hour = idx.hour + idx.minute / 60.0
    # busier in London/NY hours, quiet in Asia
    vol_shape = 0.6 + 0.9 * np.exp(-((hour - 14.0) ** 2) / 8.0) + 0.4 * np.exp(-((hour - 8.0) ** 2) / 4.0)
    sigma = 0.00018 * vol_shape                 # per-minute log-return stdev
    # slow regime drift (multi-day trends) + occasional intraday trend days
    regime = np.repeat(rng.normal(0, 0.000004, size=n // 4000 + 1), 4000)[:n]
    days_i = (idx.normalize() - idx[0].normalize()).days
    trend_day = rng.random(days_i.max() + 1) < 0.25
    td_dir = rng.choice([-1.0, 1.0], size=days_i.max() + 1)
    td = np.where(trend_day[days_i] & (hour >= 13.5) & (hour < 20), td_dir[days_i] * 0.00006, 0.0)
    rets = rng.standard_t(5, size=n) * sigma / np.sqrt(5 / 3) + regime + td
    close = price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[price], close[:-1]])
    wig = np.abs(rng.normal(0, sigma * close * 0.6))
    high = np.maximum(open_, close) + wig * rng.random(n)
    low = np.minimum(open_, close) - wig * rng.random(n)
    volume = np.round(rng.gamma(2.0, 20.0 * vol_shape), 2)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": volume}, index=idx).round(3)


def write_dukascopy_csv(df: pd.DataFrame, path: str) -> None:
    out = df.copy()
    out.insert(0, "Gmt time", out.index.strftime("%d.%m.%Y %H:%M:%S.000"))
    out.columns = ["Gmt time", "Open", "High", "Low", "Close", "Volume"]
    out.to_csv(path, index=False)
