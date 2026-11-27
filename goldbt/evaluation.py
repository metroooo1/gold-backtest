"""Prop-firm evaluation simulation (Iceberg 1-Step style).

An attempt starts with a fresh balance at a trading-day boundary and replays
the strategy's trades from there. Equity (balance + open P&L) is checked on
every bar the position is open, using the bar's worst price first:

* fail if equity <= the day's reference - the daily limit, or <= the total floor;
* pass if equity reaches initial x (1 + target), which freezes the account.

If a bar could both breach and pass, it counts as a breach (conservative).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .execution import Trade
from .features import Features


@dataclass
class Attempt:
    start_day: pd.Timestamp
    status: str           # pass | fail | open | timeout
    reason: str
    end_time: pd.Timestamp | None
    days: float
    trades: int
    final_equity: float


def run_attempt(trades: list[Trade], k0: int, start_day: pd.Timestamp, F: Features,
                cfg: Config, last_idx: int) -> Attempt:
    pc, rc = cfg.prop, cfg.risk
    init = rc.initial_balance
    target_eq = init * (1 + pc.profit_target_pct / 100)
    static_floor = init * (1 - pc.total_dd_pct / 100)
    total_usd = init * pc.total_dd_pct / 100
    day = F.bars["trading_day"].to_numpy()
    t_close = F.bars["close_time"]
    max_days = cfg.eval.max_days

    bal = init
    hwm = init
    cur_day = None
    day_ref = init
    n_tr = 0
    last_close_unreal = 0.0

    def done(status, reason, idx, equity):
        end = t_close.iloc[idx] if idx is not None else None
        d = (pd.Timestamp(day[idx]) - start_day).days + 1 if idx is not None else np.nan
        return Attempt(start_day, status, reason, end, float(d), n_tr, float(equity))

    def floor() -> float:
        if pc.total_dd_mode == "trailing":
            return max(static_floor, min(init, hwm - total_usd))
        return static_floor

    def limits():
        base = init if pc.daily_dd_base == "initial" else day_ref
        return day_ref - base * pc.daily_dd_pct / 100, floor()

    for t in trades[k0:]:
        if t.exit_idx > last_idx:
            break
        if max_days is not None and (pd.Timestamp(day[t.entry_idx]) - start_day).days >= max_days:
            return done("timeout", "", t.entry_idx, bal)
        n_tr += 1
        days = day[t.path_idx]
        if cur_day is None or days[0] != cur_day or days[-1] != days[0]:
            # slow path: day boundaries to handle bar by bar
            for j in range(len(t.path_idx)):
                if days[j] != cur_day:
                    eq_reset = bal + (last_close_unreal if j > 0 else 0.0)
                    day_ref = max(bal, eq_reset) if pc.daily_ref == "max_balance_equity" else bal
                    cur_day = days[j]
                d_lim, f_lim = limits()
                w = bal + t.path_worst[j]
                if w <= d_lim or w <= f_lim:
                    return done("fail", "daily_dd" if w <= d_lim else "total_dd", int(t.path_idx[j]), w)
                if bal + t.path_best[j] >= target_eq:
                    return done("pass", "", int(t.path_idx[j]), bal + t.path_best[j])
                last_close_unreal = t.path_close[j]
        else:
            d_lim, f_lim = limits()
            w = bal + t.path_worst
            bst = bal + t.path_best
            fail_at = np.nonzero((w <= d_lim) | (w <= f_lim))[0]
            pass_at = np.nonzero(bst >= target_eq)[0]
            fa = fail_at[0] if len(fail_at) else None
            pa = pass_at[0] if len(pass_at) else None
            if fa is not None and (pa is None or fa <= pa):
                reason = "daily_dd" if w[fa] <= d_lim else "total_dd"
                return done("fail", reason, int(t.path_idx[fa]), w[fa])
            if pa is not None:
                return done("pass", "", int(t.path_idx[pa]), bst[pa])
        bal += t.pnl_usd
        hwm = max(hwm, bal)
        last_close_unreal = 0.0
    return done("open", "", None, bal)


def rolling_eval(trades: list[Trade], F: Features, cfg: Config,
                 start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Start a fresh attempt every ``step_days`` across [start, end)."""
    bars = F.bars
    tday = pd.DatetimeIndex(bars["trading_day"].to_numpy())
    t_open = bars.index
    lo = 0 if start is None else int(np.searchsorted(t_open.values, start.tz_convert(None).to_datetime64()))
    hi = len(bars) if end is None else int(np.searchsorted(t_open.values, end.tz_convert(None).to_datetime64()))
    if hi <= lo:
        return pd.DataFrame()
    days = tday[lo:hi].unique()
    first = days[0]
    # keep the first trading day on or after each step, so holidays don't skip a slot
    want = pd.date_range(first, days[-1], freq=f"{cfg.eval.step_days}D")
    pos = np.searchsorted(days.values, want.values)
    starts = sorted({days[p] for p in pos if p < len(days)})
    entry_days = np.array([np.datetime64(bars["trading_day"].iat[t.entry_idx]) for t in trades],
                          dtype="datetime64[ns]")
    entry_idx = np.array([t.entry_idx for t in trades], dtype=int)
    rows = []
    for d in starts:
        k0 = int(np.searchsorted(entry_days, np.datetime64(d), side="left"))
        while k0 < len(trades) and entry_idx[k0] < lo:
            k0 += 1
        a = run_attempt(trades, k0, pd.Timestamp(d), F, cfg, hi - 1)
        rows.append(a.__dict__)
    return pd.DataFrame(rows)


def summarize_attempts(att: pd.DataFrame) -> dict:
    if att is None or not len(att):
        return {"attempts": 0}
    n = len(att)
    st = att["status"].value_counts()
    passed = att[att["status"] == "pass"]
    failed = att[att["status"] == "fail"]
    resolved = len(passed) + len(failed)
    return {
        "attempts": n,
        "pass_rate": round(len(passed) / n, 4),
        "fail_rate": round(len(failed) / n, 4),
        "open_rate": round(st.get("open", 0) / n, 4),
        "timeout_rate": round(st.get("timeout", 0) / n, 4),
        "pass_rate_resolved": round(len(passed) / resolved, 4) if resolved else None,
        "median_days_to_pass": float(passed["days"].median()) if len(passed) else None,
        "median_days_to_fail": float(failed["days"].median()) if len(failed) else None,
        "fail_daily_dd": int((failed["reason"] == "daily_dd").sum()),
        "fail_total_dd": int((failed["reason"] == "total_dd").sum()),
    }
