"""Build the data behind the Strategy C report.

Usage: python scripts/make_c_report.py data/gc_5m_recent.csv results/c_report

Writes c_versions.json (as written / tuned / refined), c_ideas.json (each
refinement tried), c_trades.csv (every trade of all three versions) and
bars.csv (5-minute candles with the refined version's band and VWAP).
Each JSON file carries this script's text in its "meta".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from goldbt.config import load_config  # noqa: E402
from goldbt.data import CSVSource  # noqa: E402
from goldbt.evaluation import rolling_eval  # noqa: E402
from goldbt.execution import simulate  # noqa: E402
from goldbt.features import build_features  # noqa: E402
from goldbt.strategies import generate  # noqa: E402

TZ = "America/New_York"
TUNED = ["band.mult=1.5", "strategy_a.zone=value_area"]
REFINED = TUNED + ["risk.leverage=8", "exits.b_target_r=2", "risk.risk_pct=0.75",
                   "session.vwap_anchor=globex"]
VERSIONS = [
    ("spec", "As written", "Strategy C exactly as the spec describes it.", []),
    ("tuned", "Tuned", "Noise band 1.5x wider and A allowed anywhere in the value area.", TUNED),
    ("refined", "Refined", "Tuned, plus: B trades take profit at 2R, lots capped at 8x leverage, "
     "0.75% risk per trade, VWAP from the 18:00 New York daily open.", REFINED),
]
IDEA_BASE = TUNED + ["risk.leverage=8", "session.vwap_anchor=globex"]
IDEAS = [
    ("Tuned C with the 8x leverage cap (starting point)", [], "start"),
    ("Take profit at 2R on B trades", ["exits.b_target_r=2"], "kept"),
    ("Take profit at 3R on B trades", ["exits.b_target_r=3"], "dropped"),
    ("Stop at least 1 ATR away (wider stops)", ["risk.min_stop_atr=1.0"], "dropped"),
    ("Stop at least 1.5 ATR away", ["risk.min_stop_atr=1.5"], "dropped"),
    ("Move stop to break-even at +1R", ["exits.breakeven_at_r=1.0"], "dropped"),
    ("Move stop to break-even at +1.5R", ["exits.breakeven_at_r=1.5"], "dropped"),
    ("2R take profit + 0.75% risk per trade", ["exits.b_target_r=2", "risk.risk_pct=0.75"], "kept"),
    ("2R take profit + 1% risk per trade", ["exits.b_target_r=2", "risk.risk_pct=1.0"], "dropped"),
]
REASONS = {"stop": "Stop loss", "stop_gap": "Stop loss (gapped)", "target": "Take profit",
           "trail": "Trailed out", "session_end": "16:00 close", "gap": "Closed before weekend",
           "data_end": "Data ended"}
MID = pd.Timestamp("2026-11-02", tz="UTC")


def simulate_c(m1, over, cache):
    cfg = load_config(None, ["eval.oos_fraction=0"] + over)
    key = tuple(sorted(o for o in over if o.startswith(("band.", "session.", "data."))))
    if key not in cache:
        cache[key] = build_features(m1, cfg)
    F = cache[key]
    return cfg, F, simulate(F, generate(F, cfg, "C"), cfg, "C")


def stats(trades, cfg, F):
    usd = np.array([t.pnl_usd for t in trades])
    r = np.array([t.r for t in trades])
    et = pd.DatetimeIndex([t.entry_time for t in trades])
    eq = np.cumsum(usd)
    dd = float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max()) if len(usd) else 0.0
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    att = rolling_eval(trades, F, cfg)
    days = F.bars[F.bars["upper"].notna()]["trading_day"].nunique()
    lots = np.array([t.units / cfg.costs.oz_per_lot for t in trades])
    max_lots = cfg.risk.initial_balance * 8 / np.array([t.entry for t in trades]) / cfg.costs.oz_per_lot
    passed = att[att["status"] == "pass"]
    return {
        "trades": int(len(r)), "trades_per_week": round(len(r) / (days / 5), 1),
        "win_rate_pct": round(float((r > 0).mean()) * 100),
        "total_usd": round(float(usd.sum())), "total_r": round(float(r.sum()), 1),
        "first_half_usd": round(float(usd[et < MID].sum())), "second_half_usd": round(float(usd[et >= MID].sum())),
        "worst_drawdown_usd": round(dd), "longest_losing_streak": int(best),
        "risk_per_trade_usd": round(cfg.risk.initial_balance * cfg.risk.risk_pct / 100),
        "evals_passed": int(len(passed)), "evals_failed": int((att["status"] == "fail").sum()),
        "evals_total": int(len(att)),
        "median_days_to_pass": float(passed["days"].median()) if len(passed) else None,
        "biggest_lot": round(float(lots.max()), 3), "smallest_lot": round(float(lots.min()), 3),
        "trades_over_8x": int((lots > max_lots + 1e-9).sum()),
    }


def why(t, cfg) -> str:
    up = t.side == 1
    if t.kind == "A":
        return (f"Rule A. The 4-hour trend was {'up' if up else 'down'}. Price {'dipped' if up else 'spiked'} "
                f"through the proven level at {t.level:.2f} inside the value area, and the 5-minute candle closed "
                f"back {'above' if up else 'below'} it, so it {'bought' if up else 'sold'} the next candle's open. "
                f"Take profit is the last 4-hour swing {'high' if up else 'low'}.")
    ref = ("the noise band's " + ("upper" if up else "lower") + " edge") if t.retest == 0 else \
        f"a proven level just {'above' if up else 'below'} the band"
    tp = cfg.exits.b_target_r
    tp_text = (f"Take profit at {tp:g}R; it also exits early if a candle closes back "
               f"{'below' if up else 'above'} VWAP or the band, or at 16:00.") if tp else \
        (f"No fixed take profit: it exits when a candle closes back {'below' if up else 'above'} "
         f"VWAP or the band, or at 16:00.")
    return (f"Rule B. Earlier this session a candle closed {'above' if up else 'below'} the noise band, a sign of "
            f"a trend day. Price pulled back to {ref} at {t.level:.2f}, was rejected and closed back "
            f"{'above' if up else 'below'} it, so it {'bought' if up else 'sold'} the next candle's open. {tp_text}")


def main(data_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "make_c_report.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Input", "value": Path(data_path).name}]
    m1 = CSVSource(data_path).load()
    cache: dict = {}

    versions, log = [], []
    refined_F = None
    for vid, name, desc, over in VERSIONS:
        cfg, F, trades = simulate_c(m1, over, cache)
        versions.append({"version": vid, "name": name, "description": desc,
                         "config": " ".join(over) or "(spec defaults)", **stats(trades, cfg, F)})
        b = F.bars
        for k, t in enumerate(trades, 1):
            et_in, et_out = t.entry_time.tz_convert(TZ), t.exit_time.tz_convert(TZ)
            ec = b.iloc[t.entry_idx]
            log.append({
                "version": vid, "trade_no": k, "rule": t.kind, "direction": "Long" if t.side == 1 else "Short",
                "date": et_in.strftime("%Y-%m-%d"), "weekday": et_in.strftime("%a"),
                "session": "New York AM" if et_in.hour < 12 else "New York PM",
                "entry_at": et_in.strftime("%Y-%m-%d %H:%M"), "exit_at": et_out.strftime("%Y-%m-%d %H:%M"),
                "exit_bar": b.index[t.exit_idx].tz_convert(TZ).strftime("%Y-%m-%d %H:%M"),
                "duration_min": int((t.exit_time - t.entry_time).total_seconds() // 60),
                "entry": round(t.entry, 2), "stop_loss": round(t.stop, 2),
                "take_profit": None if np.isnan(t.target) else round(t.target, 2),
                "exit": round(t.exit, 2), "how_closed": REASONS.get(t.reason, t.reason),
                "stop_usd": round(abs(t.entry - t.stop), 2),
                "lots": round(t.units / cfg.costs.oz_per_lot, 3), "lot_capped": bool(t.capped),
                "result_usd": round(t.pnl_usd, 2), "result_r": round(t.r, 2),
                "best_r": round(t.mfe_r, 2), "worst_r": round(t.mae_r, 2),
                "level": round(t.level, 2), "why": why(t, cfg),
                "entry_candle": (f"O {ec['open']:.1f}  H {ec['high']:.1f}  L {ec['low']:.1f}  C {ec['close']:.1f}"),
            })
        if vid == "refined":
            refined_F = F
    (out / "c_versions.json").write_text(json.dumps({"rows": versions, "meta": meta}, indent=1))
    pd.DataFrame(log).to_csv(out / "c_trades.csv", index=False)

    ideas = []
    for k, (label, extra, verdict) in enumerate(IDEAS, 1):
        cfg, F, trades = simulate_c(m1, IDEA_BASE + extra, cache)
        st = stats(trades, cfg, F)
        ideas.append({"order": k, "idea": label, "verdict": verdict, "config": " ".join(extra) or "(none)", **st})
    (out / "c_ideas.json").write_text(json.dumps({"rows": ideas, "meta": meta}, indent=1))

    b = refined_F.bars
    first = pd.Timestamp(min(r["entry_at"] for r in log), tz=TZ) - pd.Timedelta(days=1)
    b = b[b.index >= first.tz_convert("UTC")]
    pd.DataFrame({
        "t": b.index.tz_convert(TZ).strftime("%Y-%m-%d %H:%M"),
        "o": b["open"].round(2).values, "h": b["high"].round(2).values,
        "l": b["low"].round(2).values, "c": b["close"].round(2).values,
        "up": b["upper"].round(2).values, "lo": b["lower"].round(2).values,
        "vwap": b["vwap"].round(2).values,
    }).to_csv(out / "bars.csv", index=False)
    for v in versions:
        print({k: v[k] for k in ("name", "trades", "win_rate_pct", "total_usd", "worst_drawdown_usd",
                                 "evals_passed", "median_days_to_pass", "biggest_lot", "trades_over_8x")})
    for i in ideas:
        print({k: i[k] for k in ("idea", "total_usd", "win_rate_pct", "worst_drawdown_usd", "evals_passed",
                                 "first_half_usd", "second_half_usd")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
