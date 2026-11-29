"""Build the data files behind the results dashboard.

Usage: python scripts/make_dashboard_data.py data/gc_5m_recent.csv results/dashboard

Writes trades.csv, prices.csv, summary.json and settings.json. Each JSON file
carries this script's own text in its "meta", so the numbers can be traced.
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
from goldbt.evaluation import rolling_eval, summarize_attempts  # noqa: E402
from goldbt.execution import simulate, trades_frame  # noqa: E402
from goldbt.features import build_features  # noqa: E402
from goldbt.strategies import generate  # noqa: E402

NAMES = {"A": "A · Pullback to a level", "B": "B · Breakout retest", "C": "C · Switches between A and B"}
SETTINGS = [
    ("A", "Spec defaults", []),
    ("A", "Levels from 15-minute bars (more levels)", ["data.level_tf=15min"]),
    ("A", "Allow the whole value area, not just POC to VAL", ["strategy_a.zone=value_area"]),
    ("A", "Allow trades outside the noise band", ["strategy_a.require_inside_band=false"]),
    ("A", "All three loosenings together", ["data.level_tf=15min", "strategy_a.zone=value_area",
                                            "strategy_a.require_inside_band=false"]),
    ("B", "Spec defaults", []),
    ("B", "Max 1 trade per session (was 2)", ["strategy_b.max_trades_per_session=1"]),
    ("B", "Wider noise band (1.5x)", ["band.mult=1.5"]),
    ("B", "Band-edge retests only, no levels", ["strategy_b.use_levels=false"]),
    ("C", "Spec defaults", []),
    ("C", "Max 1 B trade per session", ["strategy_b.max_trades_per_session=1"]),
]
TARGET_R = 20.0   # +10% target / 0.5% risk per trade
TOP = [
    ("C1", "C", "C · wider band + full value area",
     "Strategy C with the noise band 1.5x wider and A allowed anywhere in the value area",
     ["band.mult=1.5", "strategy_a.zone=value_area"]),
    ("B1", "B", "B · wider band, VWAP trail",
     "Strategy B with the noise band 1.5x wider, trailing out on VWAP only",
     ["band.mult=1.5", "strategy_b.trail=vwap"]),
    ("B2", "B", "B · wider band, 1 trade a day",
     "Strategy B with the noise band 1.5x wider and at most one trade per session",
     ["band.mult=1.5", "strategy_b.max_trades_per_session=1"]),
]
REASONS = {"stop": "Stop loss hit", "stop_gap": "Stop loss (price gapped through)",
           "target": "Take profit hit", "trail": "Trailed out (price closed back through VWAP/band)",
           "session_end": "Closed at 16:00 session end", "gap": "Closed before weekend/holiday",
           "data_end": "Still open when data ended"}


def run(m1, over, strat):
    cfg = load_config(None, ["eval.oos_fraction=0"] + over)
    F = build_features(m1, cfg)
    trades = simulate(F, generate(F, cfg, strat), cfg, strat)
    df = trades_frame(trades)
    live = F.bars[F.bars["upper"].notna()]
    days = int(live["trading_day"].nunique())
    return cfg, F, trades, df, days


def main(data_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()
    m1 = CSVSource(data_path).load()
    meta = [{"label": "make_dashboard_data.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": Path(data_path).name}]

    rows, all_trades = [], []
    for s in ("A", "B", "C"):
        cfg, F, trades, df, days = run(m1, [], s)
        weeks = days / 5.0
        att = summarize_attempts(rolling_eval(trades, F, cfg))
        if len(df):
            et = pd.to_datetime(df["entry_time"]).dt.tz_convert("America/New_York")
            per_day = df.groupby(et.dt.date).size()
            d = df.assign(strategy=s,
                          entry_et=et.dt.strftime("%Y-%m-%d %H:%M"),
                          exit_et=pd.to_datetime(df["exit_time"]).dt.tz_convert("America/New_York")
                          .dt.strftime("%Y-%m-%d %H:%M"),
                          date=et.dt.strftime("%Y-%m-%d"),
                          week=(et.dt.normalize() - pd.to_timedelta(et.dt.weekday, unit="D"))
                          .dt.strftime("%Y-%m-%d"),
                          direction=np.where(df["side"] == 1, "long", "short"))
            all_trades.append(d)
        total_r = float(df["r"].sum()) if len(df) else 0.0
        r_per_week = total_r / weeks if weeks else 0.0
        wins = df["r"][df["r"] > 0]
        losses = df["r"][df["r"] <= 0]
        gl = -df["pnl_usd"][df["pnl_usd"] <= 0].sum()
        rows.append({
            "strategy": s, "name": NAMES[s], "trades": int(len(df)), "trading_days": days,
            "trades_per_week": round(len(df) / weeks, 1) if weeks else 0,
            "days_with_trade_pct": round(len(per_day) / days * 100) if len(df) else 0,
            "max_trades_per_day": int(per_day.max()) if len(df) else 0,
            "win_rate_pct": round(float((df["r"] > 0).mean()) * 100) if len(df) else None,
            "avg_win_r": round(float(wins.mean()), 2) if len(wins) else None,
            "avg_loss_r": round(float(losses.mean()), 2) if len(losses) else None,
            "expectancy_r": round(float(df["r"].mean()), 2) if len(df) else None,
            "total_r": round(total_r, 1),
            "profit_factor": round(float(df["pnl_usd"][df["pnl_usd"] > 0].sum() / gl), 2) if gl > 0 else None,
            "r_per_week": round(r_per_week, 2),
            "weeks_to_target": round(TARGET_R / r_per_week, 1) if r_per_week > 0 else None,
            "eval_attempts": att.get("attempts", 0),
            "eval_pass": int(round(att.get("pass_rate", 0) * att.get("attempts", 0))),
            "eval_fail": int(round(att.get("fail_rate", 0) * att.get("attempts", 0))),
            "eval_open": int(round(att.get("open_rate", 0) * att.get("attempts", 0))),
        })
    (out / "summary.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))

    tr = pd.concat(all_trades, ignore_index=True)
    tr = tr[["strategy", "direction", "entry_et", "exit_et", "date", "week", "reason", "entry", "stop",
             "target", "exit", "r", "pnl_usd"]].round({"entry": 2, "stop": 2, "target": 2, "exit": 2,
                                                       "r": 3, "pnl_usd": 2})
    tr.sort_values(["strategy", "entry_et"]).to_csv(out / "trades.csv", index=False)

    daily = m1["close"].tz_convert("America/New_York").resample("1D").last().dropna()
    pd.DataFrame({"date": daily.index.strftime("%Y-%m-%d"), "close": daily.round(2).values}) \
        .to_csv(out / "prices.csv", index=False)

    srows = []
    for s, label, over in SETTINGS:
        _, _, _, df, days = run(m1, over, s)
        weeks = days / 5.0
        srows.append({
            "strategy": s, "setting": label, "config": " ".join(over) or "(none)",
            "trades_per_week": round(len(df) / weeks, 1) if weeks else 0,
            "trades": int(len(df)),
            "win_rate_pct": round(float((df["r"] > 0).mean()) * 100) if len(df) else None,
            "expectancy_r": round(float(df["r"].mean()), 2) if len(df) else None,
            "total_r": round(float(df["r"].sum()), 1) if len(df) else 0.0,
        })
    (out / "settings.json").write_text(json.dumps({"rows": srows, "meta": meta}, indent=1))
    top_rows, log = [], []
    for vid, strat, name, desc, over in TOP:
        cfg, F, trades, df, days = run(m1, over, strat)
        weeks = days / 5.0
        att_df = rolling_eval(trades, F, cfg)
        att = summarize_attempts(att_df)
        r = df["r"].to_numpy()
        eq = np.cumsum(r)
        dd = float((np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq).max()) if len(r) else 0.0
        streak = best = 0
        for x in r:
            streak = streak + 1 if x <= 0 else 0
            best = max(best, streak)
        top_rows.append({
            "variant": vid, "name": name, "description": desc, "strategy": strat,
            "config": " ".join(over), "trades": int(len(df)),
            "trades_per_week": round(len(df) / weeks, 1),
            "win_rate_pct": round(float((r > 0).mean()) * 100),
            "expectancy_r": round(float(r.mean()), 2), "total_r": round(float(r.sum()), 1),
            "total_usd": round(float(df["pnl_usd"].sum()), 0),
            "max_drawdown_r": round(dd, 1), "longest_losing_streak": int(best),
            "eval_attempts": att.get("attempts", 0),
            "eval_pass": int((att_df["status"] == "pass").sum()) if len(att_df) else 0,
            "eval_fail": int((att_df["status"] == "fail").sum()) if len(att_df) else 0,
            "median_days_to_pass": att.get("median_days_to_pass"),
        })
        tz = "America/New_York"
        for k, t in enumerate(trades, 1):
            et_in = t.entry_time.tz_convert(tz)
            et_out = t.exit_time.tz_convert(tz)
            mins = int((t.exit_time - t.entry_time).total_seconds() // 60)
            log.append({
                "variant": vid, "trade_no": k, "strategy_used": t.kind,
                "direction": "Long" if t.side == 1 else "Short",
                "date": et_in.strftime("%Y-%m-%d"), "weekday": et_in.strftime("%a"),
                "session": "New York AM" if et_in.hour < 12 else "New York PM",
                "entry_time": et_in.strftime("%H:%M"), "exit_time": et_out.strftime("%Y-%m-%d %H:%M"),
                "duration_min": mins,
                "entry": round(t.entry, 2), "stop_loss": round(t.stop, 2),
                "take_profit": None if np.isnan(t.target) else round(t.target, 2),
                "exit": round(t.exit, 2), "exit_reason": REASONS.get(t.reason, t.reason),
                "stop_distance_usd": round(abs(t.entry - t.stop), 2),
                "lots": round(t.units / cfg.costs.oz_per_lot, 3),
                "risk_usd": round(cfg.risk.initial_balance * cfg.risk.risk_pct / 100, 2),
                "result_r": round(t.r, 2), "result_usd": round(t.pnl_usd, 2),
                "best_r": round(t.mfe_r, 2), "worst_r": round(t.mae_r, 2),
                "signal_at": t.signal_time.tz_convert(tz).strftime("%Y-%m-%d %H:%M"),
                "entry_at": et_in.strftime("%Y-%m-%d %H:%M"),
                "exit_bar": F.bars.index[t.exit_idx].tz_convert(tz).strftime("%Y-%m-%d %H:%M"),
                "level": round(t.level, 2), "why": why(t, cfg),
            })
        bars_cfg, bars_F = cfg, F
    (out / "top_variants.json").write_text(json.dumps({"rows": top_rows, "meta": meta}, indent=1))
    pd.DataFrame(log).to_csv(out / "trade_log.csv", index=False)

    # 5-minute bars behind the trade viewer (band from the top setups' settings)
    b = bars_F.bars
    first = pd.Timestamp(min(r["entry_at"] for r in log), tz="America/New_York") - pd.Timedelta(days=1)
    b = b[b.index >= first.tz_convert("UTC")]
    pd.DataFrame({
        "t": b.index.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M"),
        "o": b["open"].round(2).values, "h": b["high"].round(2).values,
        "l": b["low"].round(2).values, "c": b["close"].round(2).values,
        "up": b["upper"].round(2).values, "lo": b["lower"].round(2).values,
        "vwap": b["vwap"].round(2).values,
    }).to_csv(out / "bars.csv", index=False)
    print(f"wrote {out}/summary.json, trades.csv, prices.csv, settings.json, top_variants.json, "
          f"trade_log.csv, bars.csv")


def why(t, cfg) -> str:
    """Plain-English reason the rules took this trade."""
    if t.kind == "A":
        if t.side == 1:
            return (f"The 4-hour trend was up. Price dipped through the proven level at {t.level:.2f} "
                    f"(retest #{t.retest}) inside the value area, and the 5-minute candle closed back above it, "
                    f"so it bought at the open of the next candle. Target: the last 4-hour swing high at "
                    f"{t.target:.2f}.")
        return (f"The 4-hour trend was down. Price spiked through the proven level at {t.level:.2f} "
                f"(retest #{t.retest}) inside the value area, and the 5-minute candle closed back below it, "
                f"so it sold at the open of the next candle. Target: the last 4-hour swing low at "
                f"{t.target:.2f}.")
    up = t.side == 1
    ref = ("the noise band's " + ("upper" if up else "lower") + " edge") if t.retest == 0 else \
        f"a proven level just {'above' if up else 'below'} the band (retest #{t.retest})"
    trail = {"vwap": "VWAP", "band": "the band edge"}.get(
        cfg.strategy_b.trail, "VWAP or the band edge, whichever is closer")
    return (f"Earlier this session a 5-minute candle closed {'above' if up else 'below'} the noise band, "
            f"a sign of a trend day. Price pulled back to {ref} at {t.level:.2f}, was rejected and closed "
            f"back {'above' if up else 'below'} it, so it {'bought' if up else 'sold'} at the open of the next "
            f"candle. No fixed target: it exits when a candle closes back {'below' if up else 'above'} "
            f"{trail}, or at 16:00.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
