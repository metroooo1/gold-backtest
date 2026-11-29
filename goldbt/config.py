"""All tunable parameters, with the spec's starting assumptions as defaults.

Every number in the spec is a starting assumption, so nothing is hard-coded in
the strategy code: it all lives here and can be overridden from a TOML file or
from the command line with ``--set section.key=value``.
"""

from __future__ import annotations

import ast
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class DataCfg:
    entry_tf: str = "5min"          # timeframe for entries
    bias_tf: str = "4h"             # timeframe for swings / trend / profile
    level_tf: str = "1h"            # timeframe proven levels are detected on
    drop_zero_volume: bool = True   # Dukascopy exports flat zero-volume bars on weekends
    start: str | None = None        # optional "YYYY-MM-DD" filters
    end: str | None = None


@dataclass
class SessionCfg:
    tz: str = "America/New_York"
    open: str = "08:30"             # session open the noise band is anchored to
    close: str = "16:00"            # session end (B positions are flattened here)
    daily_reset: str = "17:00"      # prop-firm trading-day boundary, in `tz`
    max_gap_hours: float = 6.0      # a bigger gap to the next bar = weekend/holiday
    vwap_anchor: str = "session"    # "session" (from `open`) or "globex" (from the 18:00 ET daily open, like TradingView)
    entry_cutoff: str | None = None # no new entries at or after this time, e.g. "12:00"


@dataclass
class StructureCfg:
    swing_bars: int = 3             # lower highs (higher lows) required on each side
    profile_bin_usd: float = 0.5    # volume-profile price bin size
    value_area_pct: float = 0.70


@dataclass
class LevelCfg:
    atr_period: int = 14
    move_atr_mult: float = 1.5      # move away of >= 1.5 x ATR ...
    move_bars: int = 5              # ... within this many bars
    max_retests: int = 2            # valid for the 1st and 2nd retest only
    merge_atr_frac: float = 0.25    # skip a new level this close to an active one
    touch_tol_usd: float = 0.0      # extra tolerance when testing a touch
    max_age_days: float = 30.0


@dataclass
class BandCfg:
    lookback_sessions: int = 14
    mult: float = 1.0               # band = mult x average absolute move
    gap_adjust: bool = True         # paper: upper uses max(open, prev close)
    warmup_minutes: int = 30        # band not used this soon after the open (paper starts at +30m)


@dataclass
class StratACfg:
    zone: str = "poc_val"           # "poc_val" (between POC and VAL) or "value_area"
    zone_tol_usd: float = 0.0
    require_4h_close: str = "val"   # last 4h close must be beyond: "val", "poc" or "none"
    require_inside_band: bool = True
    allow_flipped_levels: bool = True   # a resistance level may act as support and vice versa
    stop_buffer_atr: float = 0.1    # buffer beyond the wick, in 5m ATRs ...
    stop_buffer_usd: float = 0.0    # ... plus a fixed amount
    min_rr: float = 2.0
    target_cap_r: float | None = None   # optional: take profit at N R if the swing target is further
    flatten_at_session_end: bool = False


@dataclass
class StratBCfg:
    use_band_edge: bool = True
    use_levels: bool = True
    level_max_dist_atr: float = 1.0  # proven level "just beyond" the edge: within this many 5m ATRs
    touch_tol_usd: float = 0.0
    stop_buffer_atr: float = 0.1
    stop_buffer_usd: float = 0.0
    trail: str = "tighter"          # "tighter" (VWAP or band edge), "vwap" or "band"
    trail_on_close: bool = True     # paper style: exit next open after a close beyond the trail
    max_trades_per_session: int = 2
    trend_filter: str = "off"       # "with": only trade in the 4h trend's direction; "not_against": also when no trend


@dataclass
class RiskCfg:
    initial_balance: float = 5000.0
    risk_pct: float = 0.5           # % of the starting balance risked per trade
    max_losses_per_day: int = 2
    max_trades_per_day: int | None = None
    one_position_at_a_time: bool = True
    leverage: float | None = None   # e.g. 8 -> position value capped at 8 x balance (smaller lots if needed)
    min_stop_atr: float = 0.0       # stop at least this many 5m ATRs from entry (wider stop = smaller lots)
    min_stop_usd: float = 0.0       # ... and at least this many dollars


@dataclass
class ExitCfg:
    breakeven_at_r: float | None = None  # move the stop to entry once a candle has been this many R in profit
    b_target_r: float | None = None      # fixed take profit for B trades at N R (they still trail too)
    partial_at_r: float | None = None    # take part of the position off at +N R ...
    partial_pct: float = 50.0            # ... this much of it ...
    partial_then_be: bool = True         # ... and move the rest's stop to break-even


@dataclass
class CostCfg:
    spread_usd: float = 0.35        # data is BID; longs buy at bid + spread
    slippage_usd: float = 0.10      # on market entries and stop exits
    commission_per_lot_usd: float = 0.0   # round turn, 1 lot = 100 oz
    oz_per_lot: float = 100.0


@dataclass
class PropCfg:
    profit_target_pct: float = 10.0
    daily_dd_pct: float = 3.0
    total_dd_pct: float = 6.0
    daily_dd_base: str = "initial"     # % of "initial" balance or of "day_start" balance
    daily_ref: str = "balance"         # day's reference: "balance" or "max_balance_equity" at reset
    total_dd_mode: str = "static"      # "static" floor or "trailing" on closed balance


@dataclass
class NewsCfg:
    enabled: bool = False
    calendar_csv: str = "data/news_calendar.csv"
    minutes_before: int = 15
    minutes_after: int = 15
    impact: str = "high"


@dataclass
class EvalCfg:
    step_days: int = 7              # start a fresh attempt every N calendar days
    max_days: float | None = None   # None = unlimited (the "Unlimited" evaluation)
    oos_fraction: float = 0.3       # last 30% of history held back as out-of-sample


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    session: SessionCfg = field(default_factory=SessionCfg)
    structure: StructureCfg = field(default_factory=StructureCfg)
    levels: LevelCfg = field(default_factory=LevelCfg)
    band: BandCfg = field(default_factory=BandCfg)
    strategy_a: StratACfg = field(default_factory=StratACfg)
    strategy_b: StratBCfg = field(default_factory=StratBCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    exits: ExitCfg = field(default_factory=ExitCfg)
    costs: CostCfg = field(default_factory=CostCfg)
    prop: PropCfg = field(default_factory=PropCfg)
    news: NewsCfg = field(default_factory=NewsCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _apply(obj: Any, values: dict[str, Any], where: str = "") -> None:
    known = {f.name: f for f in fields(obj)}
    for key, val in values.items():
        if key not in known:
            raise KeyError(f"unknown config key: {where}{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur):
            if not isinstance(val, dict):
                raise TypeError(f"{where}{key} must be a table")
            _apply(cur, val, f"{where}{key}.")
        else:
            setattr(obj, key, val)


def _parse_value(text: str) -> Any:
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        with open(path, "rb") as fh:
            _apply(cfg, tomllib.load(fh))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        parts = dotted.strip().split(".")
        nested: dict[str, Any] = {parts[-1]: _parse_value(raw.strip())}
        for p in reversed(parts[:-1]):
            nested = {p: nested}
        _apply(cfg, nested)
    return cfg
