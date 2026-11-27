"""Per-strategy trade statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def trade_stats(df: pd.DataFrame, initial_balance: float) -> dict:
    """Stats on a trades frame (needs ``r``, ``pnl_usd``, ``entry_time``)."""
    n = len(df)
    if n == 0:
        return {"trades": 0}
    r = df["r"].to_numpy()
    pnl = df["pnl_usd"].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    gross_win, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl <= 0].sum()
    eq = initial_balance + np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate([[initial_balance], eq]))[1:]
    dd = peak - eq
    k = int(np.argmax(dd)) if len(dd) else 0
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    span_days = (df["entry_time"].iloc[-1] - df["entry_time"].iloc[0]).days or 1
    return {
        "trades": n,
        "win_rate": round(len(wins) / n, 4),
        "avg_win_r": round(float(wins.mean()), 3) if len(wins) else None,
        "avg_loss_r": round(float(losses.mean()), 3) if len(losses) else None,
        "expectancy_r": round(float(r.mean()), 3),
        "total_r": round(float(r.sum()), 2),
        "profit_factor": round(float(gross_win / gross_loss), 3) if gross_loss > 0 else None,
        "max_drawdown_usd": round(float(dd.max()), 2),
        "max_drawdown_pct": round(float(dd[k] / peak[k] * 100), 2) if len(dd) else 0.0,
        "longest_losing_streak": int(best),
        "trades_per_month": round(n / span_days * 30.44, 2),
    }
