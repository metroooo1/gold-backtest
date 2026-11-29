"""Charts for checking the building blocks by eye before trusting any result.

For each sampled session it draws:
  top    – 4h candles, confirmed swing highs/lows, the anchored volume profile
           (POC / value area) and the proven levels active at the session end;
  bottom – the session's 5m candles, noise band, VWAP, level touches with
           their retest number, and any A/B signals.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import Config  # noqa: E402
from .data import tf_delta  # noqa: E402
from .features import Features, track_touches  # noqa: E402
from .strategies import Signal  # noqa: E402

UP, DN = "#2e9e5b", "#d24b4b"


def _candles(ax, x, o, h, l, c, width):
    col = np.where(c >= o, UP, DN)
    ax.vlines(x, l, h, color=col, lw=0.7)
    ax.bar(x, np.abs(c - o) + 1e-9, bottom=np.minimum(o, c), width=width, color=col, lw=0)


def plot_session(F: Features, cfg: Config, sess: int, signals: list[Signal], path: Path,
                 h4_bars: int = 70) -> None:
    b = F.bars
    rows = np.nonzero(b["sess_id"].to_numpy() == sess)[0]
    i0, i1 = rows[0], rows[-1]
    pre = max(0, i0 - 24)
    seg = b.iloc[pre:i1 + 1]
    t_end = b["close_time"].iloc[i1]
    h_len = tf_delta(cfg.data.bias_tf)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10), dpi=110,
                                   gridspec_kw={"height_ratios": [1, 1.1]})
    # ---------------- 4h context
    h4 = F.h4[F.h4.index + h_len <= t_end].iloc[-h4_bars:]
    x4 = np.arange(len(h4))
    _candles(ax1, x4, *(h4[k].to_numpy() for k in ("open", "high", "low", "close")), 0.6)
    pos = {t: k for k, t in enumerate(h4.index)}
    sw = F.swings[(F.swings["confirm_time"] <= t_end) & F.swings["time"].isin(h4.index)]
    for s in sw.itertuples():
        k = pos[s.time]
        if s.kind == "H":
            ax1.plot(k, s.price, "v", color="#7b3fbf", ms=7)
        else:
            ax1.plot(k, s.price, "^", color="#7b3fbf", ms=7)
    st = b.iloc[i1]
    trend = {1: "UP", -1: "DOWN", 0: "none"}[int(st["trend"])]
    if not np.isnan(st["poc"]):
        ax1.axhspan(st["val"], st["vah"], color="#2a6fdb", alpha=0.08, label="value area (70%)")
        ax1.axhline(st["poc"], color="#2a6fdb", lw=1.4, label=f"POC {st['poc']:.2f}")
        si = int(st["state_idx"])
        a0, a1 = F.states["anchor_start"].iloc[si], F.states["anchor_end"].iloc[si]
        if a0 in pos and a1 in pos:
            ax1.axvspan(pos[a0] - 0.5, pos[a1] + 0.5, color="#2a6fdb", alpha=0.05)
    lc = cfg.levels
    prices, used = track_touches(b.index.as_unit("ns").asi8, b["high"].to_numpy(), b["low"].to_numpy(),
                                 F.levels, lc.max_retests, lc.merge_atr_frac, lc.touch_tol_usd,
                                 pd.Timedelta(days=lc.max_age_days), stop_at=int(i1))
    lo4, hi4 = h4["low"].min(), h4["high"].max()
    lv = [(p, n) for p, n in zip(prices, used) if lo4 <= p <= hi4]
    for p, n in lv:
        ax1.axhline(p, color="#7b3fbf" if n else "#999", lw=0.7, ls=":")
    ax1.set_xticks(x4[::10], [t.strftime("%m-%d %H:%M") for t in h4.index[::10]], fontsize=8)
    ax1.set_title(f"4h structure at session end — trend {trend}; purple = confirmed swings; "
                  f"dotted = active proven levels ({len(lv)}; purple = retested once)", fontsize=10)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="upper left", fontsize=8, frameon=False)
    ax1.grid(alpha=0.2)

    # ---------------- 5m session
    x = np.arange(len(seg))
    _candles(ax2, x, *(seg[k].to_numpy() for k in ("open", "high", "low", "close")), 0.6)
    ax2.plot(x, seg["upper"], color="#e0802a", lw=1.2, label="noise band")
    ax2.plot(x, seg["lower"], color="#e0802a", lw=1.2)
    ax2.plot(x, seg["vwap"], color="#444", lw=1.0, ls="--", label="session VWAP")
    if not np.isnan(st["poc"]):
        ax2.axhline(st["poc"], color="#2a6fdb", lw=1.0, alpha=0.7, label="POC")
        ax2.axhspan(st["val"], st["vah"], color="#2a6fdb", alpha=0.06)
    for k, gi in enumerate(range(pre, i1 + 1)):
        for price, _kind, n in F.touches[gi]:
            ax2.plot(k, price, "o", ms=3, color="#7b3fbf")
            ax2.annotate(str(n), (k, price), fontsize=6, color="#7b3fbf",
                         xytext=(2, 2), textcoords="offset points")
    for s in signals:
        if pre <= s.i <= i1:
            k = s.i - pre
            mk = "^" if s.side == 1 else "v"
            ax2.plot(k, seg["close"].iloc[k], mk, ms=11, color=UP if s.side == 1 else DN,
                     mec="black", label=f"{s.kind} signal")
            ax2.hlines(s.stop, k, k + 6, color="black", lw=1)
    h, lab = ax2.get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    ax2.legend(uniq.values(), uniq.keys(), loc="upper left", fontsize=8, frameon=False)
    tick = list(range(0, len(seg), 12))
    ax2.set_xticks(tick, [seg.index[t].tz_convert(cfg.session.tz).strftime("%H:%M") for t in tick],
                   fontsize=8)
    day = seg.index[-1].tz_convert(cfg.session.tz).strftime("%Y-%m-%d")
    ax2.set_title(f"5m session {day} ({cfg.session.tz}) — purple dots = level touches "
                  f"(number = retest), black tick = stop", fontsize=10)
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def verify(F: Features, cfg: Config, signals: list[Signal], out_dir: str | Path,
           n: int = 6, seed: int = 1, dates: list[str] | None = None) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b = F.bars
    ok = b[(b["sess_id"] >= 0) & b["upper"].notna()]
    sessions = ok["sess_id"].unique()
    if dates:
        local = ok.index.tz_convert(cfg.session.tz).strftime("%Y-%m-%d")
        pick = [int(ok["sess_id"].iloc[np.nonzero(local == d)[0][0]]) for d in dates if (local == d).any()]
    else:
        rng = np.random.default_rng(seed)
        with_sig = sorted({int(b["sess_id"].iat[s.i]) for s in signals} & set(map(int, sessions)))
        half = min(len(with_sig), n // 2)
        pick = list(rng.choice(with_sig, half, replace=False)) if half else []
        rest = [s for s in sessions if s not in pick]
        pick += list(rng.choice(rest, min(n - len(pick), len(rest)), replace=False))
    paths = []
    for s in sorted(int(p) for p in pick):
        day = b.index[np.nonzero(b["sess_id"].to_numpy() == s)[0][0]].tz_convert(cfg.session.tz)
        p = out / f"verify_{day.strftime('%Y-%m-%d')}.png"
        plot_session(F, cfg, s, signals, p)
        paths.append(p)
    return paths


def plot_trade(F: Features, cfg: Config, t, path: Path, before: int = 36, after: int = 24) -> None:
    """One trade on 5m candles: entry, stop, target, exit, band and VWAP."""
    b = F.bars
    lo, hi = max(0, t.entry_idx - before), min(len(b) - 1, t.exit_idx + after)
    seg = b.iloc[lo:hi + 1]
    x = np.arange(len(seg))
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=120)
    _candles(ax, x, *(seg[k].to_numpy() for k in ("open", "high", "low", "close")), 0.6)
    ax.plot(x, seg["upper"], color="#e0802a", lw=1.1, label="noise band")
    ax.plot(x, seg["lower"], color="#e0802a", lw=1.1)
    ax.plot(x, seg["vwap"], color="#444", lw=1.0, ls="--", label="session VWAP")
    if t.kind == "A" and not np.isnan(seg["poc"].iloc[0]):
        ax.axhline(seg["poc"].iloc[before if before < len(seg) else 0], color="#2a6fdb", lw=0.9,
                   alpha=0.6, label="POC")
    e, xk = t.entry_idx - lo, t.exit_idx - lo
    ax.hlines(t.stop, e, xk, color=DN, lw=1.4, label=f"stop {t.stop:.2f}")
    if not np.isnan(t.target):
        ax.hlines(t.target, e, xk, color=UP, lw=1.4, label=f"target {t.target:.2f}")
    if not np.isnan(t.level):
        ax.hlines(t.level, e - 6, e, color="#7b3fbf", lw=1.4, label=f"level {t.level:.2f}")
    ax.plot(e, t.entry, "^" if t.side == 1 else "v", ms=12, color=UP if t.side == 1 else DN,
            mec="black", label=f"entry {t.entry:.2f}")
    ax.plot(xk, t.exit, "X", ms=11, color="black", label=f"exit {t.exit:.2f} ({t.reason})")
    tick = list(range(0, len(seg), 12))
    ax.set_xticks(tick, [seg.index[k].tz_convert(cfg.session.tz).strftime("%m-%d %H:%M") for k in tick],
                  fontsize=8)
    side = "LONG" if t.side == 1 else "SHORT"
    ax.set_title(f"Strategy {t.strategy} ({t.kind}) {side} — result {t.r:+.2f}R "
                 f"(${t.pnl_usd:+.0f}) — times in {cfg.session.tz}", fontsize=10)
    ax.legend(loc="best", fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
