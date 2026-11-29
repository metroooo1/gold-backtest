"""Shared building blocks: ATR, 4h swings and trend, anchored volume profile,
proven levels, the intraday noise band and session VWAP.

Look-ahead rule used throughout: a value attached to a 5-minute bar is known at
that bar's *close*. A 4h swing is known only once the ``swing_bars`` bars after
it have closed; a proven level only once its ``move_bars`` follow-up bars have
closed; the noise band only uses previous sessions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .data import resample, tf_delta


# --------------------------------------------------------------------------- ATR
def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int) -> np.ndarray:
    """Wilder ATR. Values before ``n`` bars are NaN."""
    prev = np.concatenate([[np.nan], close[:-1]])
    tr = np.nanmax(np.vstack([high - low, np.abs(high - prev), np.abs(low - prev)]), axis=0)
    out = np.full(len(tr), np.nan)
    if len(tr) < n:
        return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(tr)):
        out[i] = out[i - 1] + (tr[i] - out[i - 1]) / n
    return out


# ------------------------------------------------------------------------ swings
def find_swings(bars: pd.DataFrame, n: int, bar_len: pd.Timedelta) -> pd.DataFrame:
    """A swing high needs ``n`` lower highs on each side (mirror for lows).

    ``confirm_time`` is the close of the n-th bar after the swing bar.
    """
    h, l = bars["high"].to_numpy(), bars["low"].to_numpy()
    t = bars.index
    rows = []
    for j in range(n, len(bars) - n):
        left_h, right_h = h[j - n:j], h[j + 1:j + n + 1]
        if (h[j] > left_h).all() and (h[j] > right_h).all():
            rows.append(("H", t[j], h[j], t[j + n] + bar_len))
        left_l, right_l = l[j - n:j], l[j + 1:j + n + 1]
        if (l[j] < left_l).all() and (l[j] < right_l).all():
            rows.append(("L", t[j], l[j], t[j + n] + bar_len))
    df = pd.DataFrame(rows, columns=["kind", "time", "price", "confirm_time"])
    return df.sort_values(["confirm_time", "time"], kind="stable").reset_index(drop=True)


def structure_states(swings: pd.DataFrame) -> pd.DataFrame:
    """One row per swing confirmation: trend and the profile anchor at that moment.

    Uptrend = last two swing highs rising AND last two swing lows rising.
    Uptrend anchor = most recent swing high and the last swing low before it;
    downtrend anchor = most recent swing low and the last swing high before it.
    """
    highs: list[tuple] = []
    lows: list[tuple] = []
    rows = []
    for s in swings.itertuples(index=False):
        (highs if s.kind == "H" else lows).append((s.time, s.price))
        trend = 0
        if len(highs) >= 2 and len(lows) >= 2:
            if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]:
                trend = 1
            elif highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]:
                trend = -1
        a0 = a1 = pd.NaT
        if trend == 1:
            prior = [x for x in lows if x[0] < highs[-1][0]]
            if prior:
                a0, a1 = prior[-1][0], highs[-1][0]
        elif trend == -1:
            prior = [x for x in highs if x[0] < lows[-1][0]]
            if prior:
                a0, a1 = prior[-1][0], lows[-1][0]
        rows.append({
            "confirm_time": s.confirm_time,
            "trend": trend,
            "sh_price": highs[-1][1] if highs else np.nan,
            "sh_time": highs[-1][0] if highs else pd.NaT,
            "sl_price": lows[-1][1] if lows else np.nan,
            "sl_time": lows[-1][0] if lows else pd.NaT,
            "anchor_start": a0,
            "anchor_end": a1,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- volume profile
def volume_profile(high: np.ndarray, low: np.ndarray, vol: np.ndarray,
                   bin_size: float, va_pct: float = 0.70):
    """Spread each bar's volume evenly over the bins its range covers.

    Returns (poc, val, vah, bin_lows, hist).
    """
    if len(high) == 0:
        return np.nan, np.nan, np.nan, np.array([]), np.array([])
    base = np.floor(low.min() / bin_size) * bin_size
    lo_i = np.floor((low - base) / bin_size).astype(int)
    hi_i = np.floor((high - base) / bin_size).astype(int)
    nb = hi_i.max() + 1
    dens = vol / (hi_i - lo_i + 1)
    diff = np.zeros(nb + 1)
    np.add.at(diff, lo_i, dens)
    np.add.at(diff, hi_i + 1, -dens)
    hist = np.cumsum(diff)[:nb]
    poc_i = int(np.argmax(hist))
    total = hist.sum()
    lo, hi, acc = poc_i, poc_i, hist[poc_i]
    while acc < va_pct * total and (lo > 0 or hi < nb - 1):
        up = hist[hi + 1] if hi < nb - 1 else -1.0
        dn = hist[lo - 1] if lo > 0 else -1.0
        if up >= dn:
            hi += 1
            acc += up
        else:
            lo -= 1
            acc += dn
    centers = base + (np.arange(nb) + 0.5) * bin_size
    return centers[poc_i], base + lo * bin_size, base + (hi + 1) * bin_size, base + np.arange(nb) * bin_size, hist


# ----------------------------------------------------------------- proven levels
def find_levels(bars: pd.DataFrame, atr_period: int, mult: float, k: int,
                bar_len: pd.Timedelta) -> pd.DataFrame:
    """A proven level is a local extreme from which price moved >= mult x ATR
    away within ``k`` bars. Support = that bar's low, resistance = its high.
    Known at the close of bar j+k.
    """
    h, l, c = (bars[x].to_numpy() for x in ("high", "low", "close"))
    a = atr(h, l, c, atr_period)
    t = bars.index
    rows = []
    for j in range(1, len(bars) - k):
        if np.isnan(a[j]):
            continue
        fh, fl = h[j + 1:j + k + 1], l[j + 1:j + k + 1]
        if l[j] <= l[j - 1] and l[j] <= fl.min() and max(h[j], fh.max()) - l[j] >= mult * a[j]:
            rows.append((l[j], "S", t[j], t[j + k] + bar_len, a[j]))
        if h[j] >= h[j - 1] and h[j] >= fh.max() and h[j] - min(l[j], fl.min()) >= mult * a[j]:
            rows.append((h[j], "R", t[j], t[j + k] + bar_len, a[j]))
    df = pd.DataFrame(rows, columns=["price", "kind", "time", "confirm_time", "atr"])
    return df.sort_values("confirm_time", kind="stable").reset_index(drop=True)


def track_touches(open_time: np.ndarray, high: np.ndarray, low: np.ndarray,
                  levels: pd.DataFrame, max_retests: int, merge_frac: float,
                  tol: float, max_age: pd.Timedelta, stop_at: int | None = None):
    """Walk the entry bars and count retests of each active level.

    A retest is a new touch episode (a touching bar after a non-touching one).
    Returns, per bar, a list of ``(price, kind, retest_no)`` for levels touched
    on that bar whose retest number is <= ``max_retests``. With ``stop_at``,
    instead returns the active levels after bar ``stop_at`` as (prices, retests).
    """
    n = len(high)
    out: list[list[tuple]] = [[] for _ in range(n)]
    lv_price = levels["price"].to_numpy()
    lv_kind = levels["kind"].to_numpy()
    lv_conf = pd.DatetimeIndex(levels["confirm_time"]).as_unit("ns").asi8
    lv_atr = levels["atr"].to_numpy()
    age_ns = int(max_age.value)
    ptr = 0
    a_price = np.empty(0)
    a_kind = np.empty(0, dtype=object)
    a_n = np.empty(0, dtype=int)
    a_prev = np.empty(0, dtype=bool)
    a_born = np.empty(0, dtype=np.int64)
    for i in range(n):
        t = open_time[i]
        while ptr < len(lv_price) and lv_conf[ptr] <= t:
            p = lv_price[ptr]
            if not len(a_price) or np.abs(a_price - p).min() > merge_frac * lv_atr[ptr]:
                a_price = np.append(a_price, p)
                a_kind = np.append(a_kind, lv_kind[ptr])
                a_n = np.append(a_n, 0)
                a_prev = np.append(a_prev, False)
                a_born = np.append(a_born, lv_conf[ptr])
            ptr += 1
        if not len(a_price):
            continue
        touch = (low[i] - tol <= a_price) & (a_price <= high[i] + tol)
        a_n = a_n + (touch & ~a_prev)
        a_prev = touch
        if touch.any():
            for j in np.nonzero(touch & (a_n <= max_retests))[0]:
                out[i].append((float(a_price[j]), a_kind[j], int(a_n[j])))
        keep = (a_n <= max_retests) & (t - a_born <= age_ns)
        if not keep.all():
            a_price, a_kind, a_n, a_prev, a_born = (x[keep] for x in (a_price, a_kind, a_n, a_prev, a_born))
        if stop_at is not None and i == stop_at:
            return a_price, a_n
    if stop_at is not None:
        return a_price, a_n
    return out


# ------------------------------------------------------------- session features
def _hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


@dataclass
class Features:
    bars: pd.DataFrame                 # entry-timeframe bars + per-bar features
    h4: pd.DataFrame
    swings: pd.DataFrame
    states: pd.DataFrame
    levels: pd.DataFrame
    touches: list[list[tuple]]
    profiles: dict = field(default_factory=dict)   # (anchor_start, anchor_end) -> (poc, val, vah)


def build_features(m1: pd.DataFrame, cfg: Config) -> Features:
    dc, sc, st, lc, bc = cfg.data, cfg.session, cfg.structure, cfg.levels, cfg.band
    bars = resample(m1, dc.entry_tf)
    h4 = resample(m1, dc.bias_tf)
    lvl = resample(m1, dc.level_tf)
    e_len, h_len, l_len = tf_delta(dc.entry_tf), tf_delta(dc.bias_tf), tf_delta(dc.level_tf)
    if (bars["volume"] <= 0).all():
        bars["volume"] = 1.0

    o, h, l, c, v = (bars[x].to_numpy() for x in ("open", "high", "low", "close", "volume"))
    t_open = bars.index
    t_close = t_open + e_len
    bars["close_time"] = t_close
    bars["atr"] = atr(h, l, c, lc.atr_period)

    # --- sessions, noise band, VWAP ------------------------------------------------
    local = t_open.tz_convert(sc.tz)
    mins = local.hour * 60 + local.minute
    om, cm = _hhmm(sc.open), _hhmm(sc.close)
    in_sess = (mins >= om) & (mins < cm)
    step = int(e_len / pd.Timedelta(minutes=1))
    day_vals = local.normalize().tz_localize(None).values
    sess_id = np.full(len(bars), -1)
    codes, uniq = pd.factorize(day_vals[in_sess])
    sess_id[in_sess] = codes
    k = np.where(in_sess, (mins - om) // step, -1)

    sess_open = np.full(len(bars), np.nan)
    prev_close = np.full(len(bars), np.nan)
    first_idx = {}
    for idx in np.nonzero(in_sess)[0]:
        s = sess_id[idx]
        if s not in first_idx:
            first_idx[s] = idx
    so_by_s = np.array([o[first_idx[s]] for s in range(len(uniq))]) if len(uniq) else np.array([])
    pc_by_s = np.array([c[first_idx[s] - 1] if first_idx[s] > 0 else o[first_idx[s]]
                        for s in range(len(uniq))]) if len(uniq) else np.array([])
    sess_open[in_sess] = so_by_s[sess_id[in_sess]]
    prev_close[in_sess] = pc_by_s[sess_id[in_sess]]

    move = np.abs(c / sess_open - 1.0)
    upper = np.full(len(bars), np.nan)
    lower = np.full(len(bars), np.nan)
    if in_sess.any():
        mv = pd.DataFrame({"s": sess_id[in_sess], "k": k[in_sess], "m": move[in_sess]})
        piv = mv.pivot_table(index="s", columns="k", values="m", aggfunc="last").sort_index()
        minp = max(2, int(round(0.8 * bc.lookback_sessions)))
        sigma = piv.shift(1).rolling(bc.lookback_sessions, min_periods=minp).mean()
        sig = sigma.stack().rename("sig").reset_index()
        sig_map = pd.Series(sig["sig"].to_numpy(),
                            index=pd.MultiIndex.from_arrays([sig["s"], sig["k"]]))
        keys = pd.MultiIndex.from_arrays([sess_id[in_sess], k[in_sess]])
        sb = sig_map.reindex(keys).to_numpy()
        so, pc = sess_open[in_sess], prev_close[in_sess]
        top = np.maximum(so, pc) if bc.gap_adjust else so
        bot = np.minimum(so, pc) if bc.gap_adjust else so
        upper[in_sess] = top * (1 + bc.mult * sb)
        lower[in_sess] = bot * (1 - bc.mult * sb)
        warm = in_sess & (k * step < bc.warmup_minutes)
        upper[warm] = np.nan
        lower[warm] = np.nan

    tp = (h + l + c) / 3.0
    g = pd.DataFrame({"s": sess_id, "pv": tp * v, "v": v})
    g = g[g["s"] >= 0]
    vwap = np.full(len(bars), np.nan)
    if len(g):
        cum = g.groupby("s")[["pv", "v"]].cumsum()
        vwap[np.nonzero(sess_id >= 0)[0]] = (cum["pv"] / cum["v"].replace(0, np.nan)).to_numpy()

    rm0 = _hhmm(sc.daily_reset)
    tday0 = np.asarray((local + pd.Timedelta(minutes=24 * 60 - rm0)).normalize().tz_localize(None))
    if sc.vwap_anchor == "globex":
        gd = pd.DataFrame({"d": tday0, "pv": tp * v, "v": v})
        cum = gd.groupby("d")[["pv", "v"]].cumsum()
        vwap = (cum["pv"] / cum["v"].replace(0, np.nan)).to_numpy()

    gap_after = np.zeros(len(bars), dtype=bool)
    if len(bars) > 1:
        gaps = (t_open[1:] - t_close[:-1]) > pd.Timedelta(hours=sc.max_gap_hours)
        gap_after[:-1] = np.asarray(gaps)
        gap_after[-1] = True
    nxt = np.concatenate([sess_id[1:], [-1]])
    sess_last = in_sess & ((nxt != sess_id) | gap_after)

    rm = _hhmm(sc.daily_reset)
    shifted = local + pd.Timedelta(minutes=24 * 60 - rm)
    trading_day = shifted.normalize().tz_localize(None)

    bars["in_session"] = in_sess
    bars["sess_id"] = sess_id
    bars["sess_k"] = k
    bars["sess_last"] = sess_last
    bars["sess_open"] = sess_open
    bars["upper"] = upper
    bars["lower"] = lower
    bars["vwap"] = vwap
    bars["gap_after"] = gap_after
    bars["trading_day"] = np.asarray(trading_day)

    # --- 4h structure and anchored profile ----------------------------------------
    swings = find_swings(h4, st.swing_bars, h_len)
    states = structure_states(swings)
    h4_close_t = (h4.index + h_len).values
    hi4 = np.searchsorted(h4_close_t, t_close.values, side="right") - 1
    bars["h4_close"] = np.where(hi4 >= 0, h4["close"].to_numpy()[np.clip(hi4, 0, None)], np.nan)

    for col in ("trend", "sh_price", "sl_price", "poc", "val", "vah"):
        bars[col] = np.nan
    profiles: dict = {}
    if len(states):
        poc = np.full(len(states), np.nan)
        val = np.full(len(states), np.nan)
        vah = np.full(len(states), np.nan)
        t_open_ns = t_open.values
        for r in states.itertuples():
            if pd.isna(r.anchor_start):
                continue
            key = (r.anchor_start, r.anchor_end)
            if key not in profiles:
                i0 = np.searchsorted(t_open_ns, np.datetime64(r.anchor_start.tz_convert(None)), "left")
                i1 = np.searchsorted(t_open_ns, np.datetime64((r.anchor_end + h_len).tz_convert(None)), "left")
                p = volume_profile(h[i0:i1], l[i0:i1], v[i0:i1], st.profile_bin_usd, st.value_area_pct)
                profiles[key] = p[:3]
            poc[r.Index], val[r.Index], vah[r.Index] = profiles[key]
        states["poc"], states["val"], states["vah"] = poc, val, vah
        si = np.searchsorted(states["confirm_time"].values, t_close.values, side="right") - 1
        ok = si >= 0
        for col in ("trend", "sh_price", "sl_price", "poc", "val", "vah"):
            arr = np.full(len(bars), np.nan)
            arr[ok] = states[col].to_numpy(dtype=float)[si[ok]]
            bars[col] = arr
        bars["state_idx"] = si
    else:
        bars["state_idx"] = -1
    bars["trend"] = bars["trend"].fillna(0).astype(int)

    # --- proven levels ------------------------------------------------------------
    levels = find_levels(lvl, lc.atr_period, lc.move_atr_mult, lc.move_bars, l_len)
    touches = track_touches(t_open.as_unit("ns").asi8, h, l, levels,
                            lc.max_retests, lc.merge_atr_frac, lc.touch_tol_usd,
                            pd.Timedelta(days=lc.max_age_days))
    return Features(bars=bars, h4=h4, swings=swings, states=states, levels=levels,
                    touches=touches, profiles=profiles)
