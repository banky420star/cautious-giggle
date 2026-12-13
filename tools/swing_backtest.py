"""Backtest the swing council exactly as it trades live (Python/swing.backtest), on the markets its rules were
picked on and on markets they never saw (the honest check for selection bias).

H4 from data/exness_cache/<SYM>_M5.npy (~17 months), D1 from data/daily/<SYM>_D1.csv (2010 on).
Costs: live spread (meta_brain.SPREAD_BPS, else 1.5 bps) + 0.5 bps slippage, in and out.

    python tools/swing_backtest.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Python import meta_brain as mb  # noqa: E402
from Python import swing  # noqa: E402
from Python import indicator_council as ic  # noqa: E402

PICKED_ON = ["XAUUSD", "XAGUSD", "GBPUSD", "USDJPY", "BTCUSD"]
UNSEEN = ["EURUSD", "AUDUSD", "USDCAD", "NZDUSD", "USDCHF", "EURJPY"]


def load(sym):
    h4 = None
    p = os.path.join(ROOT, "data", "exness_cache", f"{sym}_M5.npy")
    if os.path.exists(p):
        a = np.load(p, allow_pickle=True)
        d = pd.DataFrame(a).drop_duplicates("time").sort_values("time")
        if len(d) > 30000:
            d.index = pd.to_datetime(d["time"], unit="s", utc=True)
            h4 = ic.resample_ohlc(d[["open", "high", "low", "close"]].astype(float), 240)
    d1 = None
    p = os.path.join(ROOT, "data", "daily", f"{sym}_D1.csv")
    if os.path.exists(p):
        d1 = pd.read_csv(p)
        d1.index = pd.to_datetime(d1["date"], utc=True)
        d1 = d1[["open", "high", "low", "close"]].astype(float)
        d1 = d1[d1.index >= "2010-01-01"]
    return h4, d1


def summary(tr):
    if not tr:
        return {"trades": 0}
    r = np.array([t["r"] for t in tr])
    eq = np.cumsum(r)
    half = len(r) // 2
    return {"trades": len(r), "win": round(float((r > 0).mean()), 3), "avg_r": round(float(r.mean()), 3),
            "total_r": round(float(r.sum()), 1), "max_dd_r": round(float((np.maximum.accumulate(eq) - eq).max()), 1),
            "first_half_r": round(float(r[:half].sum()), 1), "second_half_r": round(float(r[half:].sum()), 1),
            "since_2024_r": round(float(sum(t["r"] for t in tr if t["t"] >= pd.Timestamp("2024-01-01", tz="UTC"))), 1)}


def main() -> int:
    out = {}
    lines = ["| Market | Group | Trades | Win | Avg R | Total R | Max DD R | 1st half | 2nd half | Since 2024 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    groups = {"picked on": [], "unseen": []}
    for grp, syms in (("picked on", PICKED_ON), ("unseen", UNSEEN)):
        for s in syms:
            h4, d1 = load(s)
            tr = swing.backtest(h4, d1, mb.SPREAD_BPS.get(s, 1.5) + 0.5)
            st = summary(tr)
            out[s] = {"group": grp, **st, "by_rule": {}}
            for t in tr:
                k = f"{t['rule']}@{t['tf']}"
                out[s]["by_rule"][k] = round(out[s]["by_rule"].get(k, 0.0) + t["r"], 1)
            groups[grp] += tr
            if st["trades"]:
                lines.append(f"| {s} | {grp} | {st['trades']} | {st['win']:.0%} | {st['avg_r']:+.3f} | {st['total_r']:+.1f} | "
                             f"{st['max_dd_r']:.1f} | {st['first_half_r']:+.1f} | {st['second_half_r']:+.1f} | {st['since_2024_r']:+.1f} |")
    for grp, tr in groups.items():
        st = summary(sorted(tr, key=lambda t: t["t"]))
        out[f"ALL {grp}"] = st
        lines.append(f"| **all** | {grp} | {st['trades']} | {st['win']:.0%} | {st['avg_r']:+.3f} | {st['total_r']:+.1f} | "
                     f"{st['max_dd_r']:.1f} | {st['first_half_r']:+.1f} | {st['second_half_r']:+.1f} | {st['since_2024_r']:+.1f} |")
    rules = {}
    for tr in groups.values():
        for t in tr:
            k = f"{t['rule']}@{t['tf']}"
            a = rules.setdefault(k, [0, 0.0])
            a[0] += 1
            a[1] += t["r"]
    lines += ["", "| Rule | Trades | Total R | Avg R |", "|---|---|---|---|"]
    for k, (n, r) in sorted(rules.items(), key=lambda kv: -kv[1][1]):
        lines.append(f"| {k} | {n} | {r:+.1f} | {r / n:+.3f} |")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    with open(os.path.join(ROOT, "logs", "swing_backtest.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
