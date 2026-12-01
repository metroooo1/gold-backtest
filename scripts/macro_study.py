"""How much do the dollar, Treasury yields and VIX tell us about gold?

Usage: python scripts/macro_study.py [years]   (needs Yahoo Finance via yfinance)

Prints same-day vs next-day correlations and how gold did over the next
5 days in different 20-day macro regimes. Same-day correlation says how
much macro *explains* a move; next-day and regime numbers say how much
it *predicts* one.
"""

from __future__ import annotations

import sys

import pandas as pd
import yfinance as yf

TICKERS = {"gold": "GC=F", "dxy": "DX-Y.NYB", "y10": "^TNX", "vix": "^VIX"}


def load(years: int) -> pd.DataFrame:
    px = {}
    for k, t in TICKERS.items():
        d = yf.download(t, period=f"{years}y", interval="1d", progress=False, auto_adjust=False)
        d.columns = [c[0] for c in d.columns]
        px[k] = d["Close"]
    return pd.DataFrame(px).dropna()


def main(years: int = 10) -> None:
    P = load(years)
    g, dx, y, v = P.gold.pct_change(), P.dxy.pct_change(), P.y10.diff(), P.vix.pct_change()
    print(f"{len(P)} days, {P.index[0].date()} to {P.index[-1].date()}")
    print(f"same-day corr with gold: dollar {g.corr(dx):+.2f}, 10y yield {g.corr(y):+.2f}, VIX {g.corr(v):+.2f}")
    nxt = g.shift(-1)
    print(f"next-day corr with gold: dollar {nxt.corr(dx):+.2f}, 10y yield {nxt.corr(y):+.2f}, "
          f"VIX {nxt.corr(v):+.2f}, gold itself {nxt.corr(g):+.2f}")
    fwd5 = P.gold.shift(-5) / P.gold - 1
    regimes = {
        "dollar falling (20d)": P.dxy < P.dxy.shift(20),
        "yields falling (20d)": P.y10 < P.y10.shift(20),
        "dollar and yields falling": (P.dxy < P.dxy.shift(20)) & (P.y10 < P.y10.shift(20)),
        "dollar and yields rising": (P.dxy > P.dxy.shift(20)) & (P.y10 > P.y10.shift(20)),
        "gold above 50-day average": P.gold > P.gold.rolling(50).mean(),
        "VIX above 25": P.vix > 25,
    }
    for name, m in regimes.items():
        a, b = fwd5[m].dropna(), fwd5[~m].dropna()
        print(f"{name:28s} {m.mean() * 100:3.0f}% of days | next 5d gold {a.mean() * 100:+.2f}% "
              f"(up {(a > 0).mean() * 100:.0f}%) vs otherwise {b.mean() * 100:+.2f}% (up {(b > 0).mean() * 100:.0f}%)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
