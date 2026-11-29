"""Swing trading on H4 and D1: the only timeframes where the council's voters showed an edge after costs.

User 2026-11-29: trim the bot to what has evidence. tools/tv_profit_test.py (5 markets, M5..D1, costs, random
baselines, half splits) found every voter loses on M5..H1 after the spread (entries ~0R gross), while a few made
money on H4 / D1 on most markets. Those pairs are RULES below. They were picked on the same history they are
tested on (selection bias): treat the swing council as a candidate that has to prove itself on new trades.

  SwingCouncil   trades RULES: a rule's vote turning on (|vote| > ON, new side) on a closed bar opens a trade on
                 that side, unless a rule on the same timeframe votes the other way. Stop SL x ATR(14) of that
                 timeframe, target TP x ATR, closed after HOLD bars. One position per market.
                 Config: trading.swing_council. Backtest: backtest() / tools/swing_backtest.py.
  jev swing      Jev decides once per H4 bar from the H4 + D1 votes (brief()), stops in H4 ATR
                 (trading.jev_trader.timeframe: H4; Python/gemma_trader.JevTrader).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from Python import indicator_council as ic
from Python import tv_strategies as tv
from Python.meta_trader import AtrTrader

TF_MIN = {"H4": 240, "D1": 1440}
RULES = [("bb_break", "H4"), ("ema200", "H4"),
         ("roc", "D1"), ("rsi_trend", "D1"), ("ema_cross", "D1"), ("wavetrend", "D1"), ("squeeze", "D1")]
SL, TP = 1.5, 2.4
HOLD = {"H4": 18, "D1": 10}        # bars: 3 days on H4, 2 weeks on D1
ON = 0.3


def all_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Classic + TradingView votes per bar, without touching the live council's TradingView switch."""
    return pd.concat([ic.votes(df) if not ic.tradingview_on() else ic.votes(df).drop(columns=list(tv.STRATEGIES), errors="ignore"),
                      tv.votes(df)], axis=1)


def bars(mt5, symbol: str, tf: str, n: int = 400) -> pd.DataFrame | None:
    """Closed bars from the broker (position 1 = the last closed one), indexed by open time."""
    rates = mt5.copy_rates_from_pos(symbol, getattr(mt5, f"TIMEFRAME_{tf}"), 1, n)
    if rates is None or len(rates) < 60:
        return None
    df = pd.DataFrame(list(rates) if not hasattr(rates, "dtype") else rates)
    df.index = pd.to_datetime(df["time"], unit="s", utc=True)
    return df[["open", "high", "low", "close"]].astype(float)


def signal(v: pd.DataFrame, tf: str, i: int = -1, rules=None) -> tuple[int, str | None]:
    """(side, rule) when one of this timeframe's rules turns on at bar i and none of them votes against."""
    rs = [n for n, t in (rules or RULES) if t == tf and n in v.columns]
    if len(v) < 2 or not rs:
        return 0, None
    now, prev = v[rs].iloc[i], v[rs].iloc[i - 1]
    s_now = np.where(now > ON, 1, np.where(now < -ON, -1, 0))
    s_prev = np.where(prev > ON, 1, np.where(prev < -ON, -1, 0))
    fresh = [(int(a), n) for a, b, n in zip(s_now, s_prev, rs) if a != 0 and a != b]
    if not fresh:
        return 0, None
    side, name = fresh[0]
    if any(a == -side for a in s_now):
        return 0, None                              # the timeframe's own rules disagree: stand aside
    return side, name


def brief(h4: pd.DataFrame | None, d1: pd.DataFrame | None, symbol: str = "") -> str:
    """The council brief Jev reads in swing mode: H4 and D1 votes, with the proven rules marked, and (with a symbol)
    the edge-map setups switched on now with their weights (Python/edge_models.py)."""
    from Python.gemma_trader import council_brief
    votes, by_tf = {}, {}
    for tf, df in (("H4", h4), ("D1", d1)):
        if df is not None and len(df) >= 60:
            by_tf[tf] = {k: float(x) for k, x in all_votes(df).iloc[-1].items()}
            for k, x in by_tf[tf].items():
                votes[f"{k}@{tf}"] = x
    meta = {**ic.council_vote(votes, {}), "votes": votes, "assess": {}}
    proven = ", ".join(f"{n}@{t} {votes.get(f'{n}@{t}', 0.0):+.2f}" for n, t in RULES)
    text = ("All readings are on H4 and daily bars (the trade lasts up to 3 days).\n" + council_brief(meta, None)
            + f"\nIn backtests with costs these H4 / daily voters made money on gold and silver but lost on currency "
              f"pairs they were not picked on, so weigh them most on metals: {proven}.")
    if symbol and by_tf:
        from Python import edge_models
        now = (h4.index[-1] + pd.Timedelta(hours=4)) if h4 is not None and len(h4) else None   # when the bar closed
        extra = edge_models.brief_lines(symbol, by_tf, now)
        if extra:
            text += "\n" + extra
    return text


# --------------------------------------------------------------------------- live trader
class SwingCouncil(AtrTrader):
    NAME = "swing council"
    TAG = "SWING"
    FILE = "swing_council"
    DEFAULTS = {"enabled": False, "risk_pct": 2.0, "min_lot_max_risk_pct": 2.0, "max_open": 6, "magic": 80900,
                "max_per_symbol": 1, "sl_atr": SL, "tp_atr": TP}

    def step(self, mt5, symbols, can_open: bool = True, now: float | None = None, block=None) -> None:
        if not self.enabled:
            return
        now = time.time() if now is None else now
        for sym in symbols:
            if self.manage(mt5, sym, now):
                continue
            for tf in ("H4", "D1"):
                df = bars(mt5, sym, tf)
                if df is None:
                    continue
                stamp = f"{tf}:{df.index[-1].isoformat()}"
                if self.state["seen"].get(f"{sym}|{tf}") == stamp:
                    continue                         # this bar was already looked at
                self.state["seen"][f"{sym}|{tf}"] = stamp
                self._save()
                side, rule = signal(all_votes(df), tf)
                if not side:
                    continue
                why_not = block(sym) if block else None
                if not can_open or why_not or len(self.state["open"]) >= int(self.cfg["max_open"]):
                    self._event("skip", symbol=sym, rule=f"{rule}@{tf}",
                                reason="risk engine halt" if not can_open else why_not or "max open")
                    self._save()
                    continue
                self.open(mt5, sym, side, why=f"{rule}@{tf} turned {'buy' if side > 0 else 'sell'}",
                          stops=(float(self.cfg["sl_atr"]), float(self.cfg["tp_atr"])), atr_tf=tf,
                          max_hours=HOLD[tf] * TF_MIN[tf] / 60)
                if self._keys(sym):
                    break                            # one position per market


# --------------------------------------------------------------------------- backtest of exactly the live rule
def backtest(h4: pd.DataFrame | None, d1: pd.DataFrame | None, cost_bps: float, rules=None) -> list[dict]:
    """Trades the live rule would have taken, one position per market across both timeframes, in time order.
    Entry at the next bar's open, worst case when a bar touches stop and target, spread + slippage both ways."""
    events = []
    for tf, df in (("H4", h4), ("D1", d1)):
        if df is None or len(df) < 260:
            continue
        v = all_votes(df)
        atr = ic._atr(df).to_numpy()
        o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
        for i in range(250, len(df) - 2):
            side, rule = signal(v, tf, i, rules)
            if side and np.isfinite(atr[i]) and atr[i] > 0:
                events.append((df.index[i] + pd.Timedelta(minutes=TF_MIN[tf]), tf, i, side, rule, df, atr, o, h, l, c))
    events.sort(key=lambda e: e[0])
    trades, busy_until = [], pd.Timestamp.min.tz_localize("UTC")
    for t0, tf, i, side, rule, df, atr, o, h, l, c in events:
        if t0 < busy_until:
            continue
        e = o[i + 1]
        risk = SL * atr[i]
        cr = 2 * cost_bps / 1e4 * e / risk
        stop, tgt = e - side * risk, e + side * TP * atr[i]
        end = min(i + HOLD[tf], len(c) - 1)
        r, j = None, end
        for j in range(i + 1, end + 1):
            if (l[j] <= stop) if side > 0 else (h[j] >= stop):
                r = -1 - cr
                break
            if (h[j] >= tgt) if side > 0 else (l[j] <= tgt):
                r = TP / SL - cr
                break
        if r is None:
            r = side * (c[end] - e) / risk - cr
        trades.append({"t": t0, "tf": tf, "rule": rule, "side": side, "r": float(r)})
        busy_until = df.index[j] + pd.Timedelta(minutes=TF_MIN[tf])
    return trades
