"""Swing council (Python/swing.py) and Jev's H4 mode: H4 / daily stops, own hold limit, one decision per bar."""
import time

import numpy as np
import pandas as pd

from Python import swing
from test_meta_trader import FakeMT5  # noqa: E402  (tests/ is on sys.path under pytest)


class SwingMT5(FakeMT5):
    TIMEFRAME_H4, TIMEFRAME_D1 = 240, 1440

    def __init__(self, last_bar="2026-11-27 08:00"):
        super().__init__()
        self.last_bar = pd.Timestamp(last_bar, tz="UTC")
        self.asked = []

    def copy_rates_from_pos(self, sym, tf, start, n):
        self.asked.append(tf)
        if tf == self.TIMEFRAME_M5:
            return super().copy_rates_from_pos()
        step = 4 if tf == self.TIMEFRAME_H4 else 24
        t = pd.date_range(end=self.last_bar, periods=n, freq=f"{step}h")
        c = 100 + np.cumsum(np.full(n, 0.01))
        h = 1.0 if tf == self.TIMEFRAME_H4 else 3.0                 # wider bars on the higher timeframe
        return [{"time": int(x.timestamp()), "open": y, "high": y + h, "low": y - h, "close": y} for x, y in zip(t, c)]


def _bars(n=900, seed=5, freq="4h"):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.6, n))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.3, "low": np.minimum(o, c) - 0.3, "close": c}, index=idx)


def test_signal_is_causal_and_backtest_never_overlaps():
    h4, d1 = _bars(), _bars(600, 9, "1D")
    v = swing.all_votes(h4)
    for i in (400, 650, 899):
        assert swing.signal(v, "H4", i) == swing.signal(swing.all_votes(h4.iloc[:i + 1]), "H4", -1)
    tr = swing.backtest(h4, d1, 1.0)
    assert tr and all(t["tf"] in ("H4", "D1") for t in tr)
    ts = [t["t"] for t in tr]
    assert ts == sorted(ts)
    assert all(-1.5 < t["r"] < 2.0 for t in tr)                 # -1R stop .. +1.6R target, minus costs


def test_swing_council_opens_with_h4_stops_and_its_own_hold(tmp_path, monkeypatch):
    m = SwingMT5()
    sc = swing.SwingCouncil({"enabled": True}, str(tmp_path))
    monkeypatch.setattr(swing, "signal", lambda v, tf, i=-1, rules=None: (1, "bb_break") if tf == "H4" else (0, None))
    t0 = time.time()                                             # positions record their real open time
    sc.step(m, ["XAUUSDm"], now=t0)
    req = m.sent[-1]
    assert req["type"] == m.ORDER_TYPE_BUY and m.TIMEFRAME_H4 in m.asked
    stop, tgt = req["price"] - req["sl"], req["tp"] - req["price"]
    assert abs(stop / tgt - 1.5 / 2.4) < 0.02 and stop > 1.5      # H4 ATR (~2), not the M5 one (~0.4)
    pos = sc.state["open"]["XAUUSDm"]
    assert pos["max_hours"] == 72
    n = len(m.sent)
    sc.step(m, ["XAUUSDm"], now=t0 + 60)                          # same bar, position open: nothing new
    assert len(m.sent) == n
    sc.step(m, ["XAUUSDm"], now=t0 + 71 * 3600)              # still inside its 72 h
    assert "XAUUSDm" in sc.state["open"]
    sc.step(m, ["XAUUSDm"], now=t0 + 73 * 3600)              # past it: closed at market
    assert "XAUUSDm" not in sc.state["open"]


def test_jev_h4_mode(tmp_path):
    from Python.gemma_trader import JevTrader
    seen = {}

    def ask(state):
        seen.update(state)
        return {"choice": "buy", "probabilities": {"buy": 0.7, "hold": 0.3}}
    j = JevTrader({"enabled": False, "timeframe": "H4"}, str(tmp_path), ask=ask)
    t0 = 1795536000.0                                            # 2026-11-24 12:00 UTC, an H4 boundary
    assert j.slot("bar", t0 + 60) == j.slot("bar", t0 + 3 * 3600) != j.slot("bar", t0 + 4 * 3600 + 1)
    h4 = SwingMT5().copy_rates_from_pos("XAUUSDm", 240, 1, 400)
    f = pd.DataFrame(h4)
    d = j.decide("XAUUSDm", "s", "brief", f, atr_m5=2.0)
    assert d["stops"] == [1.5, 2.4] and "H4 ATR" in seen["stops"]
    j.enabled = True
    j.decisions["XAUUSDm"] = d
    m = SwingMT5()
    j.step(m, ["XAUUSDm"])
    assert m.TIMEFRAME_H4 in m.asked and j.state["open"]["XAUUSDm"]["max_hours"] == 72


def test_brief_names_the_proven_rules():
    b = swing.brief(_bars(), _bars(600, 9, "1D"))
    assert "H4 and daily" in b and "roc@D1" in b
