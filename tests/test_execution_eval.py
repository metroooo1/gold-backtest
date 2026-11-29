import numpy as np
import pandas as pd
import pytest

from goldbt.config import load_config
from goldbt.evaluation import run_attempt
from goldbt.execution import Trade, simulate
from goldbt.features import Features
from goldbt.strategies import Signal


def _features(o, h, l, c, sess_last_at=None):
    n = len(o)
    idx = pd.date_range("2024-03-04 14:00", periods=n, freq="5min", tz="UTC")
    b = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)
    b["close_time"] = idx + pd.Timedelta("5min")
    b["in_session"] = True
    b["sess_id"] = 0
    b["sess_last"] = False
    if sess_last_at is not None:
        b.iloc[sess_last_at, b.columns.get_loc("sess_last")] = True
    b["gap_after"] = False
    b["upper"] = np.nan
    b["lower"] = np.nan
    b["vwap"] = np.nan
    b["trading_day"] = idx.tz_convert(None).normalize()
    return Features(bars=b, h4=None, swings=None, states=None, levels=None, touches=[[]] * n)


def _cfg(**kv):
    over = [f"{k}={v}" for k, v in kv.items()]
    return load_config(None, ["costs.spread_usd=0.0", "costs.slippage_usd=0.0"] + over)


def test_long_stop_loses_exactly_one_r_without_costs():
    F = _features(o=[2000, 2000, 1999], h=[2001, 2001, 1999.5], l=[1999, 1999.5, 1994], c=[2000, 2000, 1995])
    cfg = _cfg()
    sig = Signal(0, 1, 1998.0, 2010.0, "A", False, False, 1999.0, 1)
    (t,) = simulate(F, [sig], cfg, "A")
    assert t.reason == "stop"
    assert t.r == pytest.approx(-1.0)
    assert t.units == pytest.approx(25.0 / 2.0)       # $25 risk over a $2 stop


def test_long_target_and_costs():
    F = _features(o=[2000, 2000, 2003], h=[2001, 2002, 2007], l=[1999, 1999.8, 2002], c=[2000, 2001, 2006])
    cfg = load_config(None, ["costs.spread_usd=0.5", "costs.slippage_usd=0.1"])
    sig = Signal(0, 1, 1998.0, 2006.0, "A", False, False, 1999.0, 1)
    (t,) = simulate(F, [sig], cfg, "A")
    assert t.entry == pytest.approx(2000.6)            # bid + spread + slippage
    assert t.reason == "target"
    assert t.r == pytest.approx((2006 - 2000.6) / (2000.6 - 1998.0))


def test_stop_wins_when_stop_and_target_share_a_bar():
    F = _features(o=[2000, 2000], h=[2001, 2010], l=[1999, 1990], c=[2000, 2000])
    (t,) = simulate(F, [Signal(0, 1, 1998.0, 2005.0, "A", False, False, 0, 1)], _cfg(), "A")
    assert t.reason == "stop"


def test_min_rr_filter_skips_trade():
    F = _features(o=[2000, 2000], h=[2001, 2001], l=[1999, 1999], c=[2000, 2000])
    assert simulate(F, [Signal(0, 1, 1998.0, 2003.0, "A", False, False, 0, 1)], _cfg(), "A") == []


def test_short_session_flatten():
    F = _features(o=[2000, 2000, 1998], h=[2001, 2000.5, 1999], l=[1999, 1997, 1996], c=[2000, 1998, 1997],
                  sess_last_at=2)
    sig = Signal(0, -1, 2002.0, np.nan, "B", False, True, 0, 0)
    (t,) = simulate(F, [sig], _cfg(), "B")
    assert t.reason == "session_end"
    assert t.r == pytest.approx((2000 - 1997) / 2.0)


def test_two_losses_stop_the_day():
    o = [2000] * 8
    h = [2001] * 8
    l = [1999, 1997, 1999, 1997, 1999, 1997, 1999, 1999]
    F = _features(o=o, h=h, l=l, c=o)
    sigs = [Signal(i, 1, 1998.0, 2010.0, "A", False, False, 0, 1) for i in (0, 2, 4)]
    trades = simulate(F, sigs, _cfg(), "A")
    assert len(trades) == 2


# ------------------------------------------------------------------ evaluation
def _trade(F, e, worst, best, pnl):
    n = len(worst)
    return Trade("X", "A", 1, None, F.bars.index[e], 0, 0, 0, None, 0, "", 1, pnl, pnl / 25,
                 0, 0, 0, 1, e, e + n - 1, np.arange(e, e + n), np.asarray(worst, float),
                 np.asarray(best, float), np.asarray(worst, float))


def _flat_F(n=40):
    return _features(o=[1.0] * n, h=[1.0] * n, l=[1.0] * n, c=[1.0] * n)


def test_eval_fails_on_daily_drawdown_from_open_loss():
    F, cfg = _flat_F(), load_config()
    t = _trade(F, 0, worst=[-50, -151], best=[0, 0], pnl=-25)   # open equity dips 3.02%
    a = run_attempt([t], 0, pd.Timestamp(F.bars.trading_day.iat[0]), F, cfg, len(F.bars) - 1)
    assert a.status == "fail" and a.reason == "daily_dd"


def test_eval_passes_at_target_including_open_profit():
    F, cfg = _flat_F(), load_config()
    trades = [_trade(F, 0, [0], [450], 450), _trade(F, 2, [0, 0], [20, 60], 10)]
    a = run_attempt(trades, 0, pd.Timestamp(F.bars.trading_day.iat[0]), F, cfg, len(F.bars) - 1)
    assert a.status == "pass" and a.trades == 2


def test_eval_breach_beats_pass_in_the_same_bar():
    F, cfg = _flat_F(), load_config()
    t = _trade(F, 0, worst=[-200], best=[600], pnl=0)
    a = run_attempt([t], 0, pd.Timestamp(F.bars.trading_day.iat[0]), F, cfg, len(F.bars) - 1)
    assert a.status == "fail"


def test_eval_total_drawdown_across_days():
    # 40 bars spread over 4 trading days, ~ -100 per day: daily limit never hit, total is
    n = 40
    idx = pd.date_range("2024-03-04 14:00", periods=n, freq="6h", tz="UTC")
    F = _flat_F(n)
    F.bars.index = idx
    F.bars["close_time"] = idx + pd.Timedelta("5min")
    F.bars["trading_day"] = idx.tz_convert(None).normalize()
    trades = [_trade(F, 4 * k, [-100], [0], -100) for k in range(4)]
    a = run_attempt(trades, 0, pd.Timestamp(F.bars.trading_day.iat[0]), F, cfg := load_config(), n - 1)
    assert a.status == "fail" and a.reason == "total_dd"


# ------------------------------------------------------------ refinements
def test_leverage_cap_shrinks_lots():
    F = _features(o=[2000, 2000, 1999], h=[2001, 2001, 1999.5], l=[1999, 1999.5, 1990], c=[2000, 2000, 1995])
    cfg = _cfg(**{"risk.leverage": 8})
    (t,) = simulate(F, [Signal(0, 1, 1999.5, 2010.0, "A", False, False, 0, 1)], cfg, "A")
    assert t.capped
    assert t.units == pytest.approx(5000 * 8 / 2000)        # 20 oz, not 25/0.5 = 50 oz
    assert t.r == pytest.approx(-0.4)                        # 20 oz x $0.50 = $10 of a $25 risk


def test_min_stop_widens_stop_and_cuts_size():
    F = _features(o=[2000, 2000, 1999], h=[2001, 2001, 1999.5], l=[1999, 1999.5, 1990], c=[2000, 2000, 1995])
    cfg = _cfg(**{"risk.min_stop_usd": 5, "strategy_a.min_rr": 0})
    (t,) = simulate(F, [Signal(0, 1, 1999.5, 2100.0, "A", False, False, 0, 1)], cfg, "A")
    assert t.stop == pytest.approx(1995.0)
    assert t.units == pytest.approx(5.0)
    assert t.r == pytest.approx(-1.0)


def test_breakeven_turns_a_loser_into_a_scratch():
    # up 2R on bar 1, then falls through the original stop
    F = _features(o=[2000, 2000, 2003], h=[2001, 2004.5, 2003], l=[1999, 1999.9, 1990], c=[2000, 2003, 1991])
    cfg = _cfg(**{"exits.breakeven_at_r": 1.0})
    (t,) = simulate(F, [Signal(0, 1, 1998.0, 2100.0, "A", False, False, 0, 1)], cfg, "A")
    assert t.be_moved and t.reason == "stop"
    assert t.r == pytest.approx(0.0)


def test_b_fixed_target():
    F = _features(o=[2000, 2000, 2003], h=[2001, 2002, 2007], l=[1999, 1999.5, 2002], c=[2000, 2001, 2006])
    cfg = _cfg(**{"exits.b_target_r": 2})
    (t,) = simulate(F, [Signal(0, 1, 1998.0, np.nan, "B", True, True, 0, 0)], cfg, "B")
    assert t.reason == "target" and t.r == pytest.approx(2.0)


def test_partial_then_break_even():
    # reaches +1R, half is banked, then falls back through entry: rest exits at break-even
    F = _features(o=[2000, 2000, 2001], h=[2001, 2002.5, 2001], l=[1999, 1999.5, 1990], c=[2000, 2001, 1991])
    cfg = _cfg(**{"exits.partial_at_r": 1.0, "exits.partial_pct": 50})
    (t,) = simulate(F, [Signal(0, 1, 1998.0, 2100.0, "A", False, False, 0, 1)], cfg, "A")
    assert t.reason == "stop" and t.be_moved
    assert t.r == pytest.approx(0.5)


def test_entry_cutoff_and_trades_per_day():
    F = _features(o=[2000] * 6, h=[2001] * 6, l=[1999] * 6, c=[2000] * 6)
    sigs = [Signal(i, 1, 1998.0, 2100.0, "A", False, False, 0, 1) for i in (0, 2)]
    assert len(simulate(F, sigs, _cfg(**{"risk.max_trades_per_day": 1}), "A")) == 1
    # bars start 14:00 UTC = 09:00 New York; a 09:00 cutoff blocks everything
    assert simulate(F, sigs, _cfg(**{"session.entry_cutoff": "'09:00'"}), "A") == []
