"""What the edge map (tools/edge_map.py) found, as weights Jev reads before each decision.

logs/jev_models.json holds two tiers:
  proven       an entry (voter + setting + timeframe) that made money pooled over every market in both the first 70%
               and the last 30% of history. Small edges, but the only ones that repeated.
  unconfirmed  one market x timeframe x session cell whose entry and exit were picked on the first 70% and that made
               money again on the last 30%. Single cells repeat worse than chance overall, so their weights are
               scaled down and Jev is told so.

brief_lines() returns the lines for one market at one moment: which of these are switched on right now (the vote is
past the setting's threshold in the setting's direction, in the model's session), which side they point to, the
exit that worked, and the weight. Only timeframes Jev is given bars for are checked.
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "logs", "jev_models.json")
SESSIONS = [("asia", 0, 7), ("london", 7, 12), ("overlap", 12, 16), ("newyork", 16, 21), ("late", 21, 24)]
_cache: dict = {"t": 0.0, "mtime": None, "data": None}


def load(path: str = PATH) -> dict:
    """The models file, re-read when it changes (checked at most once a minute)."""
    now = time.time()
    if _cache["data"] is not None and now - _cache["t"] < 60:
        return _cache["data"]
    _cache["t"] = now
    try:
        mt = os.path.getmtime(path)
        if mt != _cache["mtime"]:
            with open(path, encoding="utf-8") as f:
                _cache["data"], _cache["mtime"] = json.load(f), mt
    except (OSError, ValueError):
        _cache["data"] = {}
    return _cache["data"] or {}


def session_at(ts: pd.Timestamp) -> str:
    h = ts.hour
    for name, a, b in SESSIONS:
        if a <= h < b:
            return name
    return "late"


def _side(vote: float, setting: str) -> int:
    """+1 / -1 when this setting's entry points that way now, else 0."""
    mode, _, on = setting.partition("@")
    on = float(on or 0.3)
    s = 1 if vote > on else -1 if vote < -on else 0
    return s * (1 if mode == "follow" else -1)


def _exit_text(m: dict) -> str:
    parts = [f"stop {m['sl_atr']:g} ATR"]
    if m.get("tp_atr") and m["tp_atr"] == m["tp_atr"]:
        parts.append(f"target {m['tp_atr']:g} ATR")
    if m.get("trail_atr") and m["trail_atr"] == m["trail_atr"]:
        parts.append(f"trail {m['trail_atr']:g} ATR")
    if m.get("breakeven_r") and m["breakeven_r"] == m["breakeven_r"]:
        parts.append(f"breakeven at +{m['breakeven_r']:g}R")
    return ", ".join(parts) + f", up to {m['hold_bars']} bars"


def active(symbol: str, votes: dict, now: pd.Timestamp | None = None, data: dict | None = None) -> list[dict]:
    """Models switched on now. votes: {"H4": {voter: value}, "D1": {...}} for the timeframes Jev has bars for."""
    data = load() if data is None else data
    sym = symbol[:-1] if symbol.endswith("m") else symbol
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    sess = session_at(now)
    out = []
    for m in data.get("proven") or []:
        v = (votes.get(m["tf"]) or {}).get(m["entry"])
        if v is None:
            continue
        s = _side(float(v), m["setting"])
        if s:
            out.append({**m, "side": s, "tier": "proven"})
    for m in data.get("models") or []:
        if m.get("symbol") != sym or (m["session"] not in ("day", "all") and m["session"] != sess):
            continue
        v = (votes.get(m["tf"]) or {}).get(m["entry"])
        if v is None:
            continue
        s = _side(float(v), m["setting"])
        if s:
            out.append({**m, "side": s, "tier": "unconfirmed"})
    return out


def brief_lines(symbol: str, votes: dict, now: pd.Timestamp | None = None) -> str:
    act = active(symbol, votes, now)
    data = load()
    if not data:
        return ""
    if not act:
        return ("Tested setups (edge map): none of the setups that repeated in backtests is switched on for this "
                "market right now.")
    buy = sum(m["weight"] for m in act if m["side"] > 0)
    sell = sum(m["weight"] for m in act if m["side"] < 0)
    lines = [f"Tested setups switched on now (edge map, weights 0..1; buy weight {buy:.2f}, sell weight {sell:.2f}):"]
    for m in sorted(act, key=lambda x: -x["weight"])[:6]:
        side = "buy" if m["side"] > 0 else "sell"
        if m["tier"] == "proven":
            lines.append(f"- {side}: {m['entry']} {m['setting']} on {m['tf']} (proven on all markets, "
                         f"+{m['holdout_avg_r']:.3f}R a trade on later data), weight {m['weight']:.2f}")
        else:
            lines.append(f"- {side}: {m['entry']} {m['setting']} on {m['tf']}, {m['session']} session (unconfirmed, this "
                         f"market only: {m['holdout_trades']} later trades at {m['holdout_avg_r']:+.2f}R with "
                         f"{_exit_text(m)}), weight {m['weight']:.2f}")
    rr = data.get("repeat_rate")
    lines.append("These are small edges: weigh them as a tie-breaker, not a reason to trade on their own"
                 + (f" (only {rr:.0%} of single-market setups that looked good kept working later)." if rr else "."))
    return "\n".join(lines)
