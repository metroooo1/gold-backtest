"""Write trade logs, evaluation attempts, a summary and the equity chart."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"A": "#2a6fdb", "B": "#e0802a", "C": "#2e9e5b"}

STAT_ROWS = [
    ("trades", "Trades"), ("win_rate", "Win rate"), ("avg_win_r", "Avg win (R)"),
    ("avg_loss_r", "Avg loss (R)"), ("expectancy_r", "Expectancy (R/trade)"),
    ("profit_factor", "Profit factor"), ("max_drawdown_usd", "Max drawdown ($)"),
    ("max_drawdown_pct", "Max drawdown (%)"), ("longest_losing_streak", "Longest losing streak"),
    ("trades_per_month", "Trades per month"),
]
EVAL_ROWS = [
    ("attempts", "Attempts"), ("pass_rate", "Pass rate"), ("fail_rate", "Fail rate"),
    ("open_rate", "Still open at data end"), ("median_days_to_pass", "Median days to pass"),
    ("median_days_to_fail", "Median days to fail"), ("fail_daily_dd", "Fails: daily DD"),
    ("fail_total_dd", "Fails: total DD"),
]


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def _table(results: dict, part: str, key: str, rows) -> str:
    names = list(results)
    out = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, label in rows:
        out.append(f"| {label} | " + " | ".join(_fmt(results[s][part][key].get(k)) for s in names) + " |")
    return "\n".join(out)


def write_report(out_dir: str | Path, results: dict, trades: dict[str, pd.DataFrame],
                 attempts: dict[str, pd.DataFrame], split_time, cfg_dict: dict,
                 data_note: str, initial_balance: float) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for s, df in trades.items():
        df.to_csv(out / f"trades_{s}.csv", index=False)
    for s, df in attempts.items():
        df.to_csv(out / f"eval_attempts_{s}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"data": data_note, "split_time": str(split_time), "results": results, "config": cfg_dict},
        indent=2, default=str))

    md = [f"# Gold backtest results\n", f"Data: {data_note}  ",
          f"In-sample / out-of-sample split: {split_time}\n"]
    for part, title in (("in_sample", "In-sample"), ("out_of_sample", "Out-of-sample")):
        md += [f"## {title} — trade stats\n", _table(results, part, "stats", STAT_ROWS), "",
               f"## {title} — rolling ${initial_balance:,.0f} evaluation\n",
               _table(results, part, "eval", EVAL_ROWS), ""]
    md.append("![equity](equity_curve.png)")
    (out / "summary.md").write_text("\n".join(md))

    fig, ax = plt.subplots(figsize=(11, 5), dpi=130)
    for s, df in trades.items():
        if len(df):
            eq = initial_balance + df["pnl_usd"].cumsum()
            ax.plot(pd.to_datetime(df["exit_time"]), eq, label=f"Strategy {s}",
                    color=COLORS.get(s), lw=1.4)
    ax.axhline(initial_balance, color="#888", lw=0.8)
    if split_time is not None:
        ax.axvline(split_time, color="#444", ls="--", lw=1)
        ax.text(split_time, ax.get_ylim()[1], "  out-of-sample →", va="top", fontsize=9, color="#444")
    ax.set_ylabel("Equity, USD (fixed risk, no prop rules)")
    ax.set_title("Closed-trade equity by strategy")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png")
    plt.close(fig)
    return out / "summary.md"
