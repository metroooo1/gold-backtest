"""Trade execution: fills, costs, stops/targets/trailing exits, daily loss stop.

Prices in the data are BID. Longs buy at ask (bid + spread) and sell at bid;
shorts sell at bid and buy back at ask. When a stop and a target are both
inside one bar, the stop is assumed to fill first (conservative).

Each trade also stores a per-bar path of worst / best / close unrealised P&L,
so the prop-firm simulation can check drawdown on equity, intrabar.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .features import Features
from .strategies import Signal


@dataclass
class Trade:
    strategy: str
    kind: str
    side: int
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry: float
    stop: float
    target: float
    exit_time: pd.Timestamp
    exit: float
    reason: str
    units: float
    pnl_usd: float
    r: float
    mae_r: float
    mfe_r: float
    level: float
    retest: int
    entry_idx: int
    exit_idx: int
    path_idx: np.ndarray = field(repr=False)
    path_worst: np.ndarray = field(repr=False)
    path_best: np.ndarray = field(repr=False)
    path_close: np.ndarray = field(repr=False)
    capped: bool = False          # lot size cut by the leverage limit
    be_moved: bool = False        # stop was moved to break-even
    final_stop: float = float("nan")

    def row(self) -> dict:
        return {k: getattr(self, k) for k in (
            "strategy", "kind", "side", "signal_time", "entry_time", "entry", "stop", "target",
            "exit_time", "exit", "reason", "units", "pnl_usd", "r", "mae_r", "mfe_r", "level",
            "retest")}


def _news_blocked(t_ns: int, news: np.ndarray | None, before_ns: int, after_ns: int) -> bool:
    if news is None or not len(news):
        return False
    j = np.searchsorted(news, t_ns - after_ns, side="left")
    return j < len(news) and news[j] <= t_ns + before_ns


def simulate(F: Features, signals: list[Signal], cfg: Config, strategy: str,
             news: np.ndarray | None = None) -> list[Trade]:
    x = F.bars
    o, h, l, c = (x[k].to_numpy() for k in ("open", "high", "low", "close"))
    atr5 = x["atr"].to_numpy() if "atr" in x else np.full(len(x), np.nan)
    xc = cfg.exits
    up, lo, vw = x["upper"].to_numpy(), x["lower"].to_numpy(), x["vwap"].to_numpy()
    in_s, sid = x["in_session"].to_numpy(), x["sess_id"].to_numpy()
    last, gap = x["sess_last"].to_numpy(), x["gap_after"].to_numpy()
    day = x["trading_day"].to_numpy()
    t_open = x.index
    t_ns = t_open.as_unit("ns").asi8
    t_close = x["close_time"]
    n = len(o)
    loc = t_open.tz_convert(cfg.session.tz)
    mins = np.asarray(loc.hour * 60 + loc.minute)
    cutoff = None
    if cfg.session.entry_cutoff:
        hh, mm = cfg.session.entry_cutoff.split(":")
        cutoff = int(hh) * 60 + int(mm)

    cc, rc = cfg.costs, cfg.risk
    spread, slip = cc.spread_usd, cc.slippage_usd
    risk_usd = rc.initial_balance * rc.risk_pct / 100.0
    min_rr = cfg.strategy_a.min_rr
    bcfg = cfg.strategy_b
    before_ns = cfg.news.minutes_before * 60_000_000_000
    after_ns = cfg.news.minutes_after * 60_000_000_000

    trades: list[Trade] = []
    losses: dict = defaultdict(int)
    taken: dict = defaultdict(int)
    b_count: dict = defaultdict(int)
    next_free = 0

    for s in sorted(signals, key=lambda z: z.i):
        i, side = s.i, s.side
        if rc.one_position_at_a_time and i < next_free:
            continue
        e = i + 1
        if e >= n or gap[i] or not in_s[e] or sid[e] != sid[i]:
            continue
        if losses[day[e]] >= rc.max_losses_per_day:
            continue
        if rc.max_trades_per_day is not None and taken[day[e]] >= rc.max_trades_per_day:
            continue
        if cutoff is not None and mins[e] >= cutoff:
            continue
        if s.kind == "B" and b_count[sid[i]] >= bcfg.max_trades_per_session:
            continue
        if _news_blocked(int(t_ns[e]), news, before_ns, after_ns):
            continue

        stop0 = s.stop
        if side == 1:
            fill = o[e] + spread + slip
        else:
            fill = o[e] - slip
        min_dist = max(rc.min_stop_usd, rc.min_stop_atr * (atr5[i] if not np.isnan(atr5[i]) else 0.0))
        if min_dist > 0:
            stop0 = min(stop0, fill - min_dist) if side == 1 else max(stop0, fill + min_dist)
        dist = (fill - stop0) if side == 1 else (stop0 - fill)
        if dist <= 0:
            continue
        target = s.target
        if not np.isnan(target):
            reward = (target - fill) if side == 1 else (fill - target)
            if reward < min_rr * dist:
                continue
            cap = cfg.strategy_a.target_cap_r
            if s.kind == "A" and cap is not None and reward > cap * dist:
                target = fill + side * cap * dist
        if s.kind == "B" and xc.b_target_r is not None:
            target = fill + side * xc.b_target_r * dist
        units = risk_usd / dist
        capped = False
        if rc.leverage:
            max_units = rc.initial_balance * rc.leverage / fill
            if units > max_units:
                units, capped = max_units, True
        comm = cc.commission_per_lot_usd * units / cc.oz_per_lot

        frac, banked = 1.0, 0.0            # open fraction, dollars banked by a partial exit

        def upnl(bid: float) -> float:
            px = bid if side == 1 else bid + spread
            return banked + frac * side * units * (px - fill) - comm

        def close_pnl(px: float) -> float:
            return banked + frac * side * units * (px - fill) - comm

        part_px = None if xc.partial_at_r is None else fill + side * xc.partial_at_r * dist
        part_done = False
        stop = stop0
        be_done = False
        p_idx, p_w, p_b, p_c = [], [], [], []
        exit_px = np.nan
        reason = ""
        exit_at_next_open = False
        j = e
        while j < n:
            if exit_at_next_open:
                exit_px = (o[j] - slip) if side == 1 else (o[j] + spread + slip)
                reason = "trail"
                pnl = close_pnl(exit_px)
                p_idx.append(j); p_w.append(pnl); p_b.append(pnl); p_c.append(pnl)
                break
            first = j == e
            if side == 1:
                gap_stop = (not first) and o[j] <= stop
                hit_stop = gap_stop or l[j] <= stop
                hit_tgt = (not np.isnan(target)) and h[j] >= target
                worst, best = upnl(l[j]), upnl(h[j])
            else:
                gap_stop = (not first) and o[j] + spread >= stop
                hit_stop = gap_stop or h[j] + spread >= stop
                hit_tgt = (not np.isnan(target)) and l[j] + spread <= target
                worst, best = upnl(h[j]), upnl(l[j])
            at_open = upnl(o[j])
            if hit_stop:
                if gap_stop:
                    exit_px = (o[j] - slip) if side == 1 else (o[j] + spread + slip)
                    reason = "stop_gap"
                else:
                    exit_px = (stop - slip) if side == 1 else (stop + slip)
                    reason = "stop"
                pnl = close_pnl(exit_px)
                p_idx.append(j); p_w.append(pnl); p_b.append(max(pnl, at_open)); p_c.append(pnl)
                break
            if part_px is not None and not part_done:
                reached = (h[j] >= part_px) if side == 1 else (l[j] + spread <= part_px)
                if reached and not (hit_tgt and abs(target - fill) <= abs(part_px - fill)):
                    pct = xc.partial_pct / 100.0
                    banked += pct * side * units * (part_px - fill)
                    frac -= pct
                    part_done = True
                    if xc.partial_then_be:
                        stop = max(stop, fill) if side == 1 else min(stop, fill)
                        be_done = True
            if hit_tgt:
                exit_px = target
                reason = "target"
                pnl = close_pnl(exit_px)
                p_idx.append(j); p_w.append(min(worst, pnl)); p_b.append(pnl); p_c.append(pnl)
                break
            # bar closes with the position still open
            if (s.flatten and last[j]) or gap[j] or j == n - 1:
                exit_px = (c[j] - slip) if side == 1 else (c[j] + spread + slip)
                reason = "session_end" if (s.flatten and last[j]) else ("gap" if gap[j] else "data_end")
                pnl = close_pnl(exit_px)
                p_idx.append(j); p_w.append(min(worst, pnl)); p_b.append(best); p_c.append(pnl)
                break
            p_idx.append(j); p_w.append(worst); p_b.append(best); p_c.append(upnl(c[j]))
            if xc.breakeven_at_r is not None and not be_done:
                fav = (h[j] - fill) if side == 1 else (fill - (l[j] + spread))
                if fav >= xc.breakeven_at_r * dist:
                    stop = max(stop, fill) if side == 1 else min(stop, fill)
                    be_done = True
            if s.trail:
                if bcfg.trail == "vwap":
                    ref = vw[j]
                elif bcfg.trail == "band":
                    ref = up[j] if side == 1 else lo[j]
                else:
                    cands = [vw[j], up[j] if side == 1 else lo[j]]
                    cands = [z for z in cands if not np.isnan(z)]
                    ref = (max(cands) if side == 1 else min(cands)) if cands else np.nan
                if not np.isnan(ref):
                    if bcfg.trail_on_close:
                        if (side == 1 and c[j] < ref) or (side == -1 and c[j] > ref):
                            exit_at_next_open = True
                    else:
                        stop = max(stop, ref) if side == 1 else min(stop, ref + spread)
            j += 1

        pnl = close_pnl(exit_px)
        x_idx = p_idx[-1]
        tr = Trade(
            strategy=strategy, kind=s.kind, side=side,
            signal_time=t_close.iloc[i], entry_time=t_open[e], entry=fill, stop=stop0,
            target=target, exit_time=t_open[x_idx] if reason in ("stop_gap", "trail")
            else t_close.iloc[x_idx], exit=exit_px, reason=reason, units=units, pnl_usd=pnl,
            r=pnl / risk_usd, mae_r=min(p_w) / risk_usd, mfe_r=max(p_b) / risk_usd,
            level=s.level, retest=s.retest, entry_idx=e, exit_idx=x_idx,
            path_idx=np.asarray(p_idx), path_worst=np.asarray(p_w),
            path_best=np.asarray(p_b), path_close=np.asarray(p_c),
            capped=capped, be_moved=be_done, final_stop=stop,
        )
        trades.append(tr)
        taken[day[e]] += 1
        if pnl < 0:
            losses[day[x_idx]] += 1
        if s.kind == "B":
            b_count[sid[i]] += 1
        next_free = x_idx
    return trades


def trades_frame(trades: list[Trade]) -> pd.DataFrame:
    cols = list(Trade.__dataclass_fields__)[:18]
    return pd.DataFrame([t.row() for t in trades], columns=cols)
