"""Compute today's gold map for the trading terminal's morning brief.

Usage: python scripts/morning_brief.py [out.json]

Pulls COMEX gold futures (GC=F) from Yahoo Finance and prints a JSON object:
trend (daily and 4h), yesterday's value area, previous day/overnight/week
highs and lows, graded supply and demand zones, unfilled 1h gaps and range
context. All prices are futures prices; all times are UTC ISO strings.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from goldbt.data import resample  # noqa: E402
from goldbt.features import atr, find_swings, structure_states, volume_profile  # noqa: E402

NY = "America/New_York"
SYMBOL = "GC=F"


def load(period: str, interval: str) -> pd.DataFrame:
    d = yf.download(SYMBOL, period=period, interval=interval, progress=False, auto_adjust=False)
    if d.empty:
        raise SystemExit(f"no {interval} data from Yahoo for {SYMBOL}")
    d.columns = [c[0].lower() for c in d.columns]
    d = d[["open", "high", "low", "close", "volume"]].dropna()
    d.index = d.index.tz_convert("UTC") if d.index.tz is not None else d.index.tz_localize("UTC")
    return d


def trading_day(idx: pd.DatetimeIndex) -> np.ndarray:
    """Gold's trading day starts at 18:00 New York (17:00 close + 7h shift)."""
    return np.asarray((idx.tz_convert(NY) + pd.Timedelta(hours=7)).normalize().tz_localize(None))


def r2(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 2)


def iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").isoformat()


def zones(h1: pd.DataFrame, a1: np.ndarray, price: float, day_atr: float, trend: int, k: int = 5) -> list[dict]:
    """Supply/demand zones left fast and far: >= 3 x 1h ATR within k bars, still fresh."""
    o, h, l, c = (h1[x].to_numpy() for x in ("open", "high", "low", "close"))
    out = []
    for j in range(1, len(h1) - k):
        if np.isnan(a1[j]):
            continue
        for side in ("supply", "demand"):
            if side == "supply":
                if not (h[j] >= h[j - 1] and h[j] >= h[j + 1:j + k + 1].max()):
                    continue
                dep = (h[j] - l[j:j + k + 1].min()) / a1[j]
                top, bot = h[j], max(o[j], c[j])
            else:
                if not (l[j] <= l[j - 1] and l[j] <= l[j + 1:j + k + 1].min()):
                    continue
                dep = (h[j:j + k + 1].max() - l[j]) / a1[j]
                top, bot = min(o[j], c[j]), l[j]
            if dep < 3 or top - bot <= 0:
                continue
            after = slice(j + k + 1, len(h1))
            hh, ll, cc = h[after], l[after], c[after]
            if side == "supply":
                if (cc > top).any():          # a 1h close above the wick tip breaks it
                    continue
                touching = hh >= bot
            else:
                if (cc < bot).any():
                    continue
                touching = ll <= top
            retests = int((touching & ~np.concatenate([[False], touching[:-1]])).sum())
            if retests > 1:
                continue
            if abs((top + bot) / 2 - price) > 3 * day_atr:
                continue
            with_trend = (side == "supply" and trend == -1) or (side == "demand" and trend == 1)
            grade = "A" if dep >= 4 and retests == 0 and with_trend else "B"
            out.append({"side": side, "low": r2(bot), "high": r2(top), "grade": grade,
                        "departure_atr": round(float(dep), 1), "retests": retests, "with_trend": with_trend,
                        "origin_time": iso(h1.index[j])})
    # keep the 3 nearest each side, best grade first on ties
    res = []
    for side in ("supply", "demand"):
        zs = [z for z in out if z["side"] == side]
        zs.sort(key=lambda z: (abs((z["low"] + z["high"]) / 2 - price), z["grade"]))
        res += zs[:3]
    return res


def gaps(h1: pd.DataFrame, price: float, day_atr: float) -> list[dict]:
    """Unfilled 1h fair-value gaps (three-candle gaps) near price."""
    h, l = h1["high"].to_numpy(), h1["low"].to_numpy()
    out = []
    for i in range(2, len(h1)):
        if l[i] > h[i - 2]:
            lo_, hi_ = h[i - 2], l[i]
            if (l[i + 1:] <= lo_).any():
                continue
            kind = "up-gap (support if price falls back)"
        elif h[i] < l[i - 2]:
            lo_, hi_ = h[i], l[i - 2]
            if (h[i + 1:] >= hi_).any():
                continue
            kind = "down-gap (resistance if price rallies back)"
        else:
            continue
        if hi_ - lo_ < 0.5 or abs((lo_ + hi_) / 2 - price) > 3 * day_atr:
            continue
        out.append({"kind": kind, "low": r2(lo_), "high": r2(hi_), "time": iso(h1.index[i - 1])})
    return out[-4:]


def main(out_path: str | None = None) -> None:
    m5 = load("10d", "5m")
    h1 = load("60d", "60m")
    d1 = load("1y", "1d")
    now = m5.index[-1]
    price = float(m5["close"].iloc[-1])

    d_atr = float(atr(d1["high"].to_numpy(), d1["low"].to_numpy(), d1["close"].to_numpy(), 14)[-1])
    a1 = atr(h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy(), 14)
    a5 = atr(m5["high"].to_numpy(), m5["low"].to_numpy(), m5["close"].to_numpy(), 14)

    sma20, sma50 = d1["close"].rolling(20).mean().iloc[-1], d1["close"].rolling(50).mean().iloc[-1]
    chg20 = price / d1["close"].iloc[-21] - 1 if len(d1) > 21 else np.nan
    daily = "up" if price > sma20 > sma50 else "down" if price < sma20 < sma50 else "mixed"

    h4 = resample(h1, "4h")
    sw = find_swings(h4, 3, pd.Timedelta("4h"))
    st = structure_states(sw[sw["confirm_time"] <= now])
    trend4 = int(st["trend"].iloc[-1]) if len(st) else 0
    swing = {}
    if len(st) and not pd.isna(st["anchor_start"].iloc[-1]):
        a0, a_end = st["anchor_start"].iloc[-1], st["anchor_end"].iloc[-1] + pd.Timedelta("4h")
        seg = h1[(h1.index >= a0) & (h1.index < a_end)]
        poc, val, vah, _, _ = volume_profile(seg["high"].to_numpy(), seg["low"].to_numpy(),
                                             seg["volume"].to_numpy(), 0.5, 0.70)
        swing = {"from": iso(a0), "to": iso(st["anchor_end"].iloc[-1]), "poc": r2(poc), "vah": r2(vah), "val": r2(val)}
    last_sh = r2(st["sh_price"].iloc[-1]) if len(st) else None
    last_sl = r2(st["sl_price"].iloc[-1]) if len(st) else None

    td = trading_day(m5.index)
    today = td[-1]
    prev_days = sorted(set(td[td < today]))
    prev = m5[td == prev_days[-1]] if prev_days else m5.iloc[0:0]
    yd = {}
    if len(prev):
        poc, val, vah, _, _ = volume_profile(prev["high"].to_numpy(), prev["low"].to_numpy(),
                                             prev["volume"].to_numpy(), 0.5, 0.70)
        yd = {"date": str(pd.Timestamp(prev_days[-1]).date()), "poc": r2(poc), "vah": r2(vah), "val": r2(val),
              "high": r2(prev["high"].max()), "low": r2(prev["low"].min()), "close": r2(prev["close"].iloc[-1])}
    tdy = m5[td == today]
    overnight = {"high": r2(tdy["high"].max()), "low": r2(tdy["low"].min()), "open": r2(tdy["open"].iloc[0])} if len(tdy) else {}

    h1_td = pd.Series(trading_day(h1.index), index=h1.index)
    wk = pd.Series(pd.DatetimeIndex(h1_td.values).to_period("W-FRI"), index=h1.index)
    this_wk = wk.iloc[-1]
    last_wk = h1[wk == this_wk - 1]
    week = {"high": r2(last_wk["high"].max()), "low": r2(last_wk["low"].min())} if len(last_wk) else {}

    d5 = d1.iloc[-5:]
    rng_hi, rng_lo = float(d5["high"].max()), float(d5["low"].min())
    where_in_value = None
    if yd:
        where_in_value = "above value" if price > yd["vah"] else "below value" if price < yd["val"] else "inside value"

    brief = {
        "symbol": SYMBOL, "generated_at": datetime.now(timezone.utc).isoformat(), "as_of": iso(now),
        "price": r2(price),
        "atr": {"daily": r2(d_atr), "h1": r2(a1[-1]), "m5": r2(a5[-1])},
        "trend": {"daily": daily, "daily_sma20": r2(sma20), "daily_sma50": r2(sma50),
                  "change_20d_pct": r2(chg20 * 100), "h4": {1: "up", -1: "down", 0: "none"}[trend4],
                  "last_swing_high": last_sh, "last_swing_low": last_sl},
        "swing_profile": swing,
        "yesterday": yd, "overnight": overnight, "last_week": week,
        "range_5d": {"high": r2(rng_hi), "low": r2(rng_lo),
                     "position_pct": r2((price - rng_lo) / (rng_hi - rng_lo) * 100) if rng_hi > rng_lo else None},
        "price_vs_yesterday_value": where_in_value,
        "zones": zones(h1, a1, price, d_atr, trend4),
        "gaps": gaps(h1, price, d_atr),
    }
    text = json.dumps(brief, indent=1)
    if out_path:
        Path(out_path).write_text(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
