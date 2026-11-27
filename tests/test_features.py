import numpy as np
import pandas as pd
import pytest

from goldbt.config import load_config
from goldbt.features import (build_features, find_levels, find_swings, structure_states,
                             track_touches, volume_profile)
from goldbt.synthetic import make_m1


def _bars(highs, lows, freq="4h"):
    idx = pd.date_range("2024-01-01", periods=len(highs), freq=freq, tz="UTC")
    h, l = np.asarray(highs, float), np.asarray(lows, float)
    return pd.DataFrame({"open": (h + l) / 2, "high": h, "low": l, "close": (h + l) / 2,
                         "volume": 1.0}, index=idx)


def test_swing_needs_three_lower_highs_each_side_and_confirms_late():
    highs = [10, 11, 12, 15, 12, 11, 10, 9]
    lows = [h - 1 for h in highs]
    b = _bars(highs, lows)
    sw = find_swings(b, 3, pd.Timedelta("4h"))
    hs = sw[sw.kind == "H"]
    assert len(hs) == 1 and hs.price.iloc[0] == 15
    # swing bar is index 3, confirmed at the close of bar 6
    assert hs.confirm_time.iloc[0] == b.index[6] + pd.Timedelta("4h")


def test_equal_high_is_not_a_swing():
    highs = [10, 11, 12, 15, 15, 11, 10, 9, 8]
    b = _bars(highs, [h - 1 for h in highs])
    assert (find_swings(b, 3, pd.Timedelta("4h")).kind == "H").sum() == 0


def test_trend_up_needs_rising_highs_and_lows():
    t = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    sw = pd.DataFrame({"kind": ["L", "H", "L", "H"], "time": t, "price": [100, 110, 105, 115],
                       "confirm_time": t + pd.Timedelta("12h")})
    st = structure_states(sw)
    assert st.trend.iloc[-1] == 1
    # anchor: last swing high and the swing low before it
    assert st.anchor_start.iloc[-1] == t[2] and st.anchor_end.iloc[-1] == t[3]
    sw2 = sw.assign(price=[100, 110, 95, 115])     # lower low -> no trend
    assert structure_states(sw2).trend.iloc[-1] == 0


def test_volume_profile_poc_and_value_area():
    # one fat bar of volume at 100-101, thin volume elsewhere
    high = np.array([101.0, 105.0, 96.0])
    low = np.array([100.0, 104.0, 95.0])
    vol = np.array([80.0, 10.0, 10.0])
    poc, val, vah, _, hist = volume_profile(high, low, vol, 0.5, 0.7)
    assert 100 <= poc <= 101
    assert val <= 100 and vah >= 101
    assert hist.sum() == pytest.approx(100.0)


def test_levels_and_retest_counting():
    # support at 100: bar 2's low, then a 3+ ATR rally
    highs = [103, 102, 101, 104, 107, 109, 110, 111, 110, 109]
    lows = [102, 101, 100, 102, 105, 107, 108, 109, 108, 107]
    b = _bars(highs, lows, "1h")
    lv = find_levels(b, atr_period=2, mult=1.5, k=5, bar_len=pd.Timedelta("1h"))
    sup = lv[(lv.kind == "S") & (lv.price == 100)]
    assert len(sup) == 1
    conf = sup.confirm_time.iloc[0]
    assert conf == b.index[7] + pd.Timedelta("1h")
    # entry bars after confirmation: touch, away, touch, away, touch -> retests 1, 2, then dropped
    t = pd.date_range(conf, periods=6, freq="5min").as_unit("ns").asi8
    h = np.array([100.5, 103, 100.2, 103, 100.1, 100.1])
    l = np.array([99.5, 102, 99.8, 102, 99.9, 99.9])
    out = track_touches(t, h, l, sup, max_retests=2, merge_frac=0.25, tol=0.0,
                        max_age=pd.Timedelta(days=30))
    assert [x[0][2] if x else None for x in out] == [1, None, 2, None, None, None]


@pytest.fixture(scope="module")
def synth():
    return make_m1(days=70, seed=3)


def test_no_lookahead(synth):
    """Features up to T must not change when later data is added."""
    cfg = load_config()
    cut = synth.index[0] + pd.Timedelta(days=50, hours=15, minutes=7)
    full = build_features(synth, cfg)
    part = build_features(synth[synth.index < cut], cfg)
    pb, fb = part.bars, full.bars
    done = pb.index[pb["close_time"] <= cut]
    cols = ["upper", "lower", "vwap", "trend", "poc", "val", "vah", "h4_close", "sh_price",
            "sl_price", "atr", "sess_open"]
    pd.testing.assert_frame_equal(pb.loc[done, cols], fb.loc[done, cols])
    n = len(done)
    assert part.touches[:n] == full.touches[:n]


def test_band_uses_previous_sessions_only(synth):
    cfg = load_config()
    F = build_features(synth, cfg)
    b = F.bars
    live = b[b.upper.notna()]
    assert live.sess_id.min() >= int(0.8 * cfg.band.lookback_sessions)
    assert (live.upper >= live.lower).all()
    assert (live.sess_k * 5 >= cfg.band.warmup_minutes).all()
