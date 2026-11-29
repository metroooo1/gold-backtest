"""Signal generation for Strategies A, B and C.

A signal is decided at the close of bar ``i``; the execution engine fills it
at the open of bar ``i + 1``. Signals never look at bars after ``i``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .features import Features


@dataclass
class Signal:
    i: int              # signal bar index (entry at i + 1 open)
    side: int           # +1 long, -1 short
    stop: float
    target: float       # NaN = no fixed target (Strategy B trails instead)
    kind: str           # "A" or "B"
    trail: bool
    flatten: bool       # flatten at session end
    level: float
    retest: int


def breakout_state(bars) -> np.ndarray:
    """Per bar: direction of the latest close outside the noise band within the
    session so far, including this bar (+1 above, -1 below, 0 none yet)."""
    sid = bars["sess_id"].to_numpy()
    c, up, lo = bars["close"].to_numpy(), bars["upper"].to_numpy(), bars["lower"].to_numpy()
    out = np.zeros(len(c), dtype=int)
    cur_s, d = -1, 0
    for i in np.nonzero(sid >= 0)[0]:
        if sid[i] != cur_s:
            cur_s, d = sid[i], 0
        if not np.isnan(up[i]):
            if c[i] > up[i]:
                d = 1
            elif c[i] < lo[i]:
                d = -1
        out[i] = d
    return out


def _entry_ok(b, i: int) -> bool:
    """The next bar must exist and still be inside the same session."""
    return (i + 1 < len(b["sid"]) and b["in_s"][i] and not b["last"][i]
            and not b["gap"][i] and b["sid"][i + 1] == b["sid"][i])


def _arrays(F: Features) -> dict:
    x = F.bars
    return {
        "o": x["open"].to_numpy(), "h": x["high"].to_numpy(), "l": x["low"].to_numpy(),
        "c": x["close"].to_numpy(), "atr": x["atr"].to_numpy(),
        "up": x["upper"].to_numpy(), "lo": x["lower"].to_numpy(),
        "in_s": x["in_session"].to_numpy(), "sid": x["sess_id"].to_numpy(),
        "last": x["sess_last"].to_numpy(), "gap": x["gap_after"].to_numpy(),
        "trend": x["trend"].to_numpy(), "poc": x["poc"].to_numpy(), "val": x["val"].to_numpy(),
        "vah": x["vah"].to_numpy(), "sh": x["sh_price"].to_numpy(), "sl": x["sl_price"].to_numpy(),
        "h4c": x["h4_close"].to_numpy(),
    }


def strategy_a(F: Features, cfg: Config, allowed: np.ndarray | None = None) -> list[Signal]:
    """Trend pullback into a proven level inside the swing profile's value area."""
    a, spread = cfg.strategy_a, cfg.costs.spread_usd
    b = _arrays(F)
    sigs: list[Signal] = []
    for i, touched in enumerate(F.touches):
        if not touched:
            continue
        tr = b["trend"][i]
        if tr == 0 or np.isnan(b["poc"][i]) or not _entry_ok(b, i):
            continue
        if allowed is not None and not allowed[i]:
            continue
        c, h, l = b["c"][i], b["h"][i], b["l"][i]
        if a.require_inside_band:
            if np.isnan(b["up"][i]) or not (b["lo"][i] <= c <= b["up"][i]):
                continue
        poc, val, vah, h4c = b["poc"][i], b["val"][i], b["vah"][i], b["h4c"][i]
        buf = a.stop_buffer_atr * (b["atr"][i] if not np.isnan(b["atr"][i]) else 0.0) + a.stop_buffer_usd
        tol = a.zone_tol_usd
        best = None
        for price, kind, n in touched:
            if tr == 1:
                if not a.allow_flipped_levels and kind != "S":
                    continue
                if a.require_4h_close == "val" and not h4c > val:
                    continue
                if a.require_4h_close == "poc" and not h4c > poc:
                    continue
                hi_z = poc if a.zone == "poc_val" else vah
                if not (val - tol <= price <= hi_z + tol):
                    continue
                if not (l < price < c):           # wick through, close back above
                    continue
                cand = Signal(i, 1, l - buf, b["sh"][i], "A", False, a.flatten_at_session_end, price, n)
            else:
                if not a.allow_flipped_levels and kind != "R":
                    continue
                if a.require_4h_close == "val" and not h4c < vah:
                    continue
                if a.require_4h_close == "poc" and not h4c < poc:
                    continue
                lo_z = poc if a.zone == "poc_val" else val
                if not (lo_z - tol <= price <= vah + tol):
                    continue
                if not (c < price < h):
                    continue
                cand = Signal(i, -1, h + spread + buf, b["sl"][i], "A", False, a.flatten_at_session_end, price, n)
            if best is None or (n, abs(c - price)) < (best.retest, abs(c - best.level)):
                best = cand
        if best is not None:
            sigs.append(best)
    return sigs


def strategy_b(F: Features, cfg: Config, allowed: np.ndarray | None = None) -> list[Signal]:
    """Breakout retest: after a close outside the band, buy/sell the first
    rejection at the band edge or at a proven level just beyond it."""
    bc, spread = cfg.strategy_b, cfg.costs.spread_usd
    b = _arrays(F)
    state = breakout_state(F.bars)
    sigs: list[Signal] = []
    for i in range(1, len(b["c"])):
        if not _entry_ok(b, i) or b["sid"][i - 1] != b["sid"][i]:
            continue
        d = state[i - 1]                       # breakout must be on an earlier bar
        if d == 0 or np.isnan(b["up"][i]):
            continue
        if bc.trend_filter == "with" and b["trend"][i] != d:
            continue
        if bc.trend_filter == "not_against" and b["trend"][i] == -d:
            continue
        if allowed is not None and not allowed[i]:
            continue
        c, h, l, o = b["c"][i], b["h"][i], b["l"][i], b["o"][i]
        atr_i = b["atr"][i] if not np.isnan(b["atr"][i]) else 0.0
        buf = bc.stop_buffer_atr * atr_i + bc.stop_buffer_usd
        refs: list[tuple[float, int]] = []
        if d == 1:
            edge = b["up"][i]
            if bc.use_band_edge and l <= edge + bc.touch_tol_usd and c > edge:
                refs.append((edge, 0))
            if bc.use_levels:
                for price, _k, n in F.touches[i]:
                    if edge <= price <= edge + bc.level_max_dist_atr * atr_i and c > price:
                        refs.append((price, n))
            if refs:
                price, n = max(refs)
                sigs.append(Signal(i, 1, l - buf, np.nan, "B", True, True, price, n))
        else:
            edge = b["lo"][i]
            if bc.use_band_edge and h >= edge - bc.touch_tol_usd and c < edge:
                refs.append((edge, 0))
            if bc.use_levels:
                for price, _k, n in F.touches[i]:
                    if edge - bc.level_max_dist_atr * atr_i <= price <= edge and c < price:
                        refs.append((price, n))
            if refs:
                price, n = min(refs)
                sigs.append(Signal(i, -1, h + spread + buf, np.nan, "B", True, True, price, n))
    return sigs


def strategy_c(F: Features, cfg: Config) -> list[Signal]:
    """Regime switch: A only while no close outside the band yet this session,
    B only after one."""
    state = breakout_state(F.bars)
    a_allowed = state == 0
    prev = np.concatenate([[0], state[:-1]])
    b_allowed = prev != 0
    sigs = strategy_a(F, cfg, a_allowed) + strategy_b(F, cfg, b_allowed)
    return sorted(sigs, key=lambda s: (s.i, s.kind))


def generate(F: Features, cfg: Config, name: str) -> list[Signal]:
    name = name.upper()
    if name == "A":
        return strategy_a(F, cfg)
    if name == "B":
        return strategy_b(F, cfg)
    if name == "C":
        return strategy_c(F, cfg)
    raise ValueError(f"unknown strategy {name!r}")
