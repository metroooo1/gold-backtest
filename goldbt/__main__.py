"""Command line: ``python -m goldbt {run,verify,synth}``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from .config import load_config
from .data import CSVSource, load_news
from .evaluation import rolling_eval, summarize_attempts
from .execution import simulate, trades_frame
from .features import build_features
from .metrics import trade_stats
from .report import write_report
from .strategies import generate


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _prepare(args):
    cfg = load_config(args.config, args.set)
    src = CSVSource(args.data, cfg.data.drop_zero_volume, cfg.data.start, cfg.data.end)
    _log(f"loading {args.data}")
    m1 = src.load()
    if m1.empty:
        sys.exit("no bars loaded — check the file and the data.start / data.end filters")
    _log(f"{len(m1):,} 1m bars, {m1.index[0]} → {m1.index[-1]}")
    _log("building features (swings, profile, levels, noise band, VWAP)")
    F = build_features(m1, cfg)
    _log(f"{len(F.bars):,} {cfg.data.entry_tf} bars, {len(F.swings)} swings, "
         f"{len(F.levels)} level candidates")
    news = None
    if cfg.news.enabled:
        if not Path(cfg.news.calendar_csv).exists():
            sys.exit(f"news filter enabled but {cfg.news.calendar_csv} does not exist")
        news = load_news(cfg.news.calendar_csv, cfg.news.impact)
        _log(f"news filter on: {len(news)} events")
    return cfg, m1, F, news


def cmd_run(args) -> None:
    cfg, m1, F, news = _prepare(args)
    t0, t1 = F.bars.index[0], F.bars.index[-1]
    split = t0 + (t1 - t0) * (1 - cfg.eval.oos_fraction) if cfg.eval.oos_fraction > 0 else None
    if split is not None:
        split = split.floor("D")
    results, tdfs, atts = {}, {}, {}
    for s in [x.strip().upper() for x in args.strategies.split(",")]:
        sigs = generate(F, cfg, s)
        trades = simulate(F, sigs, cfg, s, news)
        df = trades_frame(trades)
        _log(f"strategy {s}: {len(sigs)} signals → {len(trades)} trades")
        res = {}
        for part, lo, hi in (("in_sample", None, split), ("out_of_sample", split, None)):
            if part == "out_of_sample" and split is None:
                res[part] = {"stats": {"trades": 0}, "eval": {"attempts": 0}}
                continue
            m = pd.Series(True, index=df.index)
            if lo is not None:
                m &= df["entry_time"] >= lo
            if hi is not None:
                m &= df["entry_time"] < hi
            sub = [t for t, keep in zip(trades, m) if keep]
            att = rolling_eval(sub, F, cfg, lo, hi)
            if len(att):
                att.insert(0, "part", part)
            atts.setdefault(s, []).append(att)
            res[part] = {"stats": trade_stats(df[m].reset_index(drop=True), cfg.risk.initial_balance),
                         "eval": summarize_attempts(att)}
        results[s] = res
        tdfs[s] = df
        atts[s] = pd.concat([a for a in atts[s] if len(a)], ignore_index=True) if any(
            len(a) for a in atts[s]) else pd.DataFrame()
    note = args.data_note or Path(args.data).name
    path = write_report(args.out, results, tdfs, atts, split, cfg.to_dict(), note,
                        cfg.risk.initial_balance)
    _log(f"report written to {path}")
    print(Path(path).read_text())


def cmd_verify(args) -> None:
    from .verify import verify
    cfg, m1, F, _ = _prepare(args)
    sigs = []
    for s in ("A", "B"):
        sigs += generate(F, cfg, s)
    paths = verify(F, cfg, sigs, args.out, n=args.n, seed=args.seed,
                   dates=args.dates.split(",") if args.dates else None)
    for p in paths:
        _log(f"wrote {p}")


def cmd_charts(args) -> None:
    from .verify import plot_trade
    cfg, m1, F, news = _prepare(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in [x.strip().upper() for x in args.strategies.split(",")]:
        trades = simulate(F, generate(F, cfg, s), cfg, s, news)
        for k, t in enumerate(trades[: args.max]):
            p = out / f"trade_{s}_{k + 1:03d}_{t.entry_time.strftime('%Y%m%d_%H%M')}.png"
            plot_trade(F, cfg, t, p)
        _log(f"strategy {s}: charted {min(len(trades), args.max)} of {len(trades)} trades")


def cmd_synth(args) -> None:
    from .synthetic import make_m1, write_dukascopy_csv
    df = make_m1(days=args.days, start=args.start, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    write_dukascopy_csv(df, args.out)
    _log(f"wrote {len(df):,} synthetic 1m bars to {args.out} (for testing only)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="goldbt", description="XAUUSD intraday backtest harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", required=True, help="1-minute XAUUSD CSV (Dukascopy export)")
        sp.add_argument("--config", help="TOML config (see config.example.toml)")
        sp.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override one parameter, repeatable")
        sp.add_argument("--out", default="results")

    r = sub.add_parser("run", help="backtest strategies and simulate evaluations")
    common(r)
    r.add_argument("--strategies", default="A,B,C")
    r.add_argument("--data-note", help="label for the data in the report")
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("verify", help="draw building-block charts for sample sessions")
    common(v)
    v.add_argument("--n", type=int, default=6)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--dates", help="comma-separated session dates YYYY-MM-DD")
    v.set_defaults(fn=cmd_verify, out="results/verify")

    ch = sub.add_parser("charts", help="draw one chart per trade (entry, stop, target, exit)")
    common(ch)
    ch.add_argument("--strategies", default="A,B,C")
    ch.add_argument("--max", type=int, default=50, help="max charts per strategy")
    ch.set_defaults(fn=cmd_charts, out="results/trade_charts")

    s = sub.add_parser("synth", help="write synthetic test data (NOT for real conclusions)")
    s.add_argument("--out", default="data/synthetic_xauusd_m1.csv")
    s.add_argument("--days", type=int, default=240)
    s.add_argument("--start", default="2024-01-01")
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_synth)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
