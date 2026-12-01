"""Do 'important' levels hold better than ordinary turning points?

Usage: python scripts/level_study.py data/gc_5m_recent.csv

Candidates are every 1-hour local high/low (a bar whose low is below both
neighbours', or whose high is above). Each gets a quality profile:
  departure  - how far price ran away within 5 hours, in 1h ATRs
  speed      - hours it took to get 1.5 ATR away (fast = sharp rejection)
  volume     - origin bar volume vs the 20-bar average
  confluence - within 0.25 ATR of the prior day's POC/VAH/VAL/high/low or a $25 round number
For every later retest (first touch of each retest episode, after the level is
known), the outcome on 5-minute bars:
  held  - price moved 1 ATR away in the expected direction first
  broke - a 5-minute candle closed 0.5 ATR through the level first
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from goldbt.data import CSVSource, resample  # noqa: E402
from goldbt.features import atr, volume_profile  # noqa: E402

TZ = "America/New_York"


def prior_day_refs(m5: pd.DataFrame) -> dict:
    """For each trading day (17:00 ET reset), the previous day's POC, VAH, VAL, high and low."""
    loc = m5.index.tz_convert(TZ)
    tday = (loc + pd.Timedelta(hours=7)).normalize().tz_localize(None)
    out, prev = {}, None
    for d, g in m5.groupby(np.asarray(tday)):
        if prev is not None:
            poc, val, vah, _, _ = volume_profile(prev["high"].to_numpy(), prev["low"].to_numpy(),
                                                 prev["volume"].to_numpy(), 0.5, 0.70)
            out[pd.Timestamp(d)] = [poc, vah, val, prev["high"].max(), prev["low"].min()]
        prev = g
    return out, np.asarray(tday)


def main(path: str) -> None:
    m1 = CSVSource(path).load()
    m5 = resample(m1, "5min")
    h1 = resample(m1, "1h")
    a1 = atr(h1["high"].to_numpy(), h1["low"].to_numpy(), h1["close"].to_numpy(), 14)
    hh, ll, vv = h1["high"].to_numpy(), h1["low"].to_numpy(), h1["volume"].to_numpy()
    vavg = pd.Series(vv).rolling(20, min_periods=5).mean().to_numpy()
    refs, m5_day = prior_day_refs(m5)

    levels = []
    K = 5
    for j in range(1, len(h1) - K):
        if np.isnan(a1[j]):
            continue
        for kind in ("S", "R"):
            if kind == "S":
                if not (ll[j] < ll[j - 1] and ll[j] < ll[j + 1]):
                    continue
                price = ll[j]
                run = hh[j:j + K + 1].max() - price
                far = np.nonzero(hh[j:j + K + 1] - price >= 1.5 * a1[j])[0]
            else:
                if not (hh[j] > hh[j - 1] and hh[j] > hh[j + 1]):
                    continue
                price = hh[j]
                run = price - ll[j:j + K + 1].min()
                far = np.nonzero(price - ll[j:j + K + 1] >= 1.5 * a1[j])[0]
            t_known = h1.index[j + K] + pd.Timedelta(hours=1)
            day_key = pd.Timestamp((h1.index[j].tz_convert(TZ) + pd.Timedelta(hours=7)).normalize().tz_localize(None))
            ref = refs.get(day_key)
            conf = False
            if ref is not None:
                conf = any(abs(price - r) <= 0.25 * a1[j] for r in ref)
            conf = conf or abs(price - round(price / 25) * 25) <= 0.25 * a1[j]
            levels.append({"price": price, "kind": kind, "atr": a1[j], "known": t_known,
                           "departure": run / a1[j], "speed": (far[0] if len(far) else np.nan),
                           "volume": vv[j] / vavg[j] if vavg[j] else np.nan, "confluence": conf,
                           "origin": h1.index[j]})
    L = pd.DataFrame(levels)

    o, h, l, c = (m5[k].to_numpy() for k in ("open", "high", "low", "close"))
    t5 = m5.index
    rows = []
    for lv in L.itertuples():
        start = t5.searchsorted(lv.known)
        end = min(len(t5), t5.searchsorted(lv.known + pd.Timedelta(days=10)))
        retest, touching = 0, False
        for i in range(start, end):
            touch = l[i] <= lv.price <= h[i]
            if touch and not touching:
                retest += 1
                if retest > 3:
                    break
                expect_up = c[i - 1] > lv.price if i > 0 else lv.kind == "S"
                outcome = "open"
                for k in range(i, min(end, i + 96)):
                    if expect_up:
                        if h[k] - lv.price >= lv.atr:
                            outcome = "held"; break
                        if c[k] <= lv.price - 0.5 * lv.atr:
                            outcome = "broke"; break
                    else:
                        if lv.price - l[k] >= lv.atr:
                            outcome = "held"; break
                        if c[k] >= lv.price + 0.5 * lv.atr:
                            outcome = "broke"; break
                hour = t5[i].tz_convert(TZ).hour
                rows.append({**lv._asdict(), "retest": retest, "outcome": outcome, "hour": hour,
                             "with_origin": (lv.kind == "S") == expect_up})
            touching = touch
    R = pd.DataFrame(rows)
    R = R[R["outcome"] != "open"]
    R["held"] = R["outcome"] == "held"

    def show(title, g):
        t = R.groupby(g, observed=True)["held"].agg(["size", "mean"]).rename(columns={"size": "retests", "mean": "held_rate"})
        t["held_rate"] = (t["held_rate"] * 100).round(0)
        print(f"\n{title}\n{t.to_string()}")

    print(f"levels: {len(L)}, decided retests: {len(R)}, overall held rate {R['held'].mean() * 100:.0f}%")
    show("By departure strength (ATRs moved away within 5h)", pd.cut(R["departure"], [0, 1, 1.5, 2.5, 4, 99]))
    show("By speed (hours to get 1.5 ATR away; NaN = never)", R["speed"].fillna(9).clip(upper=9).astype(int))
    show("By origin volume vs average", pd.cut(R["volume"], [0, 0.8, 1.2, 2, 99]))
    show("By retest number", R["retest"])
    show("By confluence (prior-day POC/VAH/VAL/high/low or $25 round number)", R["confluence"])
    show("Approached from the side it originally rejected (support from above / resistance from below)", R["with_origin"])
    strong = (R["departure"] >= 2.5) & (R["speed"] <= 2)
    show("Strong & fast (>=2.5 ATR within 2h) vs the rest", strong)
    show("Strong & fast, first retest only", strong & (R["retest"] == 1))
    show("Strong & fast + first retest + right side", strong & (R["retest"] == 1) & R["with_origin"])
    R.to_csv(Path(path).with_name("level_study_retests.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1])
