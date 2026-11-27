import pandas as pd
import pytest

from goldbt.config import load_config
from goldbt.data import load_m1_csv, resample


def test_dukascopy_gmt_export(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("Gmt time,Open,High,Low,Close,Volume\n"
                 "02.01.2024 00:00:00.000,2063.1,2063.5,2062.9,2063.2,1.5\n"
                 "02.01.2024 00:01:00.000,2063.2,2063.4,2063.0,2063.3,0.8\n"
                 "06.01.2024 00:00:00.000,2050.0,2050.0,2050.0,2050.0,0\n")
    df = load_m1_csv(p)
    assert len(df) == 2                                   # flat zero-volume bar dropped
    assert df.index[0] == pd.Timestamp("2024-01-02 00:00", tz="UTC")


def test_dukascopy_local_time_export_converts_to_utc(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("Local time,Open,High,Low,Close,Volume\n"
                 "02.01.2024 02:00:00.000 GMT+0200,1,2,0.5,1.5,3\n")
    assert load_m1_csv(p).index[0] == pd.Timestamp("2024-01-02 00:00", tz="UTC")


def test_dukascopy_node_epoch_ms(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("timestamp,open,high,low,close,volume\n1704153600000,1,2,0.5,1.5,3\n")
    assert load_m1_csv(p).index[0] == pd.Timestamp("2024-01-02 00:00", tz="UTC")


def test_resample_5m():
    idx = pd.date_range("2024-01-02", periods=10, freq="1min", tz="UTC")
    df = pd.DataFrame({"open": range(10), "high": range(1, 11), "low": range(10),
                       "close": range(10), "volume": 1.0}, index=idx)
    r = resample(df, "5min")
    assert list(r["open"]) == [0, 5] and list(r["high"]) == [5, 10] and list(r["volume"]) == [5, 5]


def test_overrides_and_unknown_keys(tmp_path):
    cfg = load_config(None, ["risk.risk_pct=0.25", "strategy_a.zone=value_area", "eval.max_days=none"])
    assert cfg.risk.risk_pct == 0.25 and cfg.strategy_a.zone == "value_area" and cfg.eval.max_days is None
    with pytest.raises(KeyError):
        load_config(None, ["risk.nope=1"])
    toml = tmp_path / "c.toml"
    toml.write_text("[prop]\ndaily_dd_pct = 4.0\n")
    assert load_config(toml).prop.daily_dd_pct == 4.0
