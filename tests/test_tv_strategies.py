"""TradingView voters: bounded, and causal (a vote never changes when later bars arrive)."""
import numpy as np
import pandas as pd

from Python import indicator_council as ic
from Python import tv_strategies as tv


def _bars(n=900, seed=3):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.3, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.random(n) * 0.2
    lo = np.minimum(o, c) - rng.random(n) * 0.2
    idx = pd.date_range("2026-09-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


def test_votes_bounded_and_named():
    v = tv.votes(_bars())
    assert list(v.columns) == list(tv.STRATEGIES)
    assert v.abs().max().max() <= 1.0
    assert (v.iloc[300:] != 0).any().sum() >= 5      # most voters actually say something


def test_causal():
    df = _bars()
    full = tv.votes(df)
    for cut in (400, 650, 899):
        part = tv.votes(df.iloc[:cut + 1])
        pd.testing.assert_series_equal(part.iloc[-1], full.iloc[cut], check_names=False, atol=1e-9)


def test_council_switch():
    df = _bars()
    try:
        ic.use_tradingview(False)
        assert "squeeze" not in ic.votes(df).columns
        ic.use_tradingview(True)
        v = ic.votes(df)
        assert "squeeze" in v.columns and "ema_cross" in v.columns
        r = ic.readings(df)
        assert "chandelier" in r and r["chandelier"]["text"]
        assert ic.describe("hull@H1").startswith("TV Hull")
    finally:
        ic.use_tradingview(False)
