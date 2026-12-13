"""Edge map (tools/edge_map.py) and the weights Jev reads from it (Python/edge_models.py)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import edge_map as em  # noqa: E402
from Python import edge_models  # noqa: E402


def _bars(prices, step="1h"):
    c = np.asarray(prices, float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-01-05", periods=len(c), freq=step, tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1, "close": c}, index=idx)


def test_fixed_exit_hits_target_and_stop():
    df = _bars([100] * 5 + [100 + k for k in range(1, 20)])          # steady climb after bar 4
    atr = np.ones(len(df))
    ex = {"id": "t", "kind": "fixed", "sl": 1.0, "tp": 2.0, "hold": 1.0}
    oc = em.simulate(df, atr, ex, 10, 0.0)
    assert abs(oc[1][0][5] - 2.0) < 1e-9                              # long: target (+2R)
    assert abs(oc[-1][0][5] + 1.0) < 1e-9                             # short: stopped (-1R)


def test_breakeven_and_trail_lock_in():
    up = [100] * 5 + [100 + k for k in range(1, 6)] + [105 - k for k in range(1, 12)]   # up 5, then all the way back
    df = _bars(up)
    atr = np.ones(len(df))
    plain = em.simulate(df, atr, {"id": "p", "kind": "time", "sl": 3.0, "tp": None, "hold": 1.0}, 20, 0.0)
    be = em.simulate(df, atr, {"id": "b", "kind": "breakeven", "sl": 3.0, "tp": None, "hold": 1.0, "be": 1.0}, 20, 0.0)
    tr = em.simulate(df, atr, {"id": "r", "kind": "trail", "sl": 3.0, "tp": None, "hold": 1.0, "trail": 1.5}, 20, 0.0)
    assert plain[1][0][4] < 0 <= be[1][0][4] + 1e-9                  # breakeven turns a loser into ~0
    assert tr[1][0][4] > be[1][0][4]                                 # the trail keeps part of the run


def test_events_follow_and_fade():
    vote = np.zeros(400)
    vote[300:310] = 0.8
    i, s = em.events(vote, 0.3, 1)
    assert list(i) == [300] and list(s) == [1]
    i, s = em.events(vote, 0.3, -1)
    assert list(s) == [-1]
    assert not len(em.events(vote, 0.9, 1)[0])


def test_jev_weights_switch_on_by_vote_and_session():
    data = {"repeat_rate": 0.3,
            "proven": [{"tf": "D1", "entry": "ema200", "setting": "follow@0.6", "holdout_avg_r": 0.045, "weight": 0.3}],
            "models": [{"symbol": "XAUUSD", "tf": "H4", "session": "asia", "entry": "roc", "setting": "follow@0.6",
                        "weight": 0.4, "holdout_trades": 19, "holdout_avg_r": 0.26, "sl_atr": 1.5, "tp_atr": 4.0,
                        "hold_bars": 18}]}
    asia = pd.Timestamp("2026-11-27 04:00", tz="UTC")
    act = edge_models.active("XAUUSDm", {"D1": {"ema200": -1.0}, "H4": {"roc": 0.9}}, asia, data)
    assert {(m["entry"], m["side"]) for m in act} == {("ema200", -1), ("roc", 1)}
    london = pd.Timestamp("2026-11-27 09:00", tz="UTC")
    act = edge_models.active("XAUUSDm", {"D1": {"ema200": 0.2}, "H4": {"roc": 0.9}}, london, data)
    assert act == []                                                 # vote too weak, model's session not open
    assert edge_models.active("GBPUSDm", {"H4": {"roc": 0.9}}, asia, data) == []
