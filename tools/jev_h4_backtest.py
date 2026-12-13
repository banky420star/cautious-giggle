"""Jev on H4, as he trades live now: sampled past H4 bars, the swing brief (H4 + daily votes, Python/swing.brief),
his options (tight / normal / wide stop in H4 ATR, trading.jev_trader.options_h4), held up to swing_hours,
trades only at min_confidence. Each call is scored against what price did next, with costs.

Data: H4 from data/exness_cache/<SYM>_M5.npy (else data/dukascopy), D1 from data/daily (bars closed before the
moment only). Costs 1 Jev API call per moment. Result: logs/jev_h4_backtest.json.

    python tools/jev_h4_backtest.py [--per-market 15]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Python import indicator_council as ic  # noqa: E402
from Python import meta_brain as mb  # noqa: E402
from Python import swing  # noqa: E402
from Python.gemma_trader import JevTrader  # noqa: E402

MARKETS = ["XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "BTCUSD"]


def load(sym):
    p = os.path.join(ROOT, "data", "exness_cache", f"{sym}_M5.npy")
    m5 = None
    if os.path.exists(p):
        d = pd.DataFrame(np.load(p, allow_pickle=True)).drop_duplicates("time").sort_values("time")
        if len(d) > 30000:
            d.index = pd.to_datetime(d["time"], unit="s", utc=True)
            m5 = d[["open", "high", "low", "close"]].astype(float)
    if m5 is None:
        d = pd.read_parquet(os.path.join(ROOT, "data", "dukascopy", f"{sym}m_5m.parquet"))
        d.index = pd.to_datetime(d["time"], utc=True)
        m5 = d[["open", "high", "low", "close"]].astype(float)
    h4 = ic.resample_ohlc(m5, 240)
    d1 = pd.read_csv(os.path.join(ROOT, "data", "daily", f"{sym}_D1.csv"))
    d1.index = pd.to_datetime(d1["date"], utc=True)
    return h4, d1[["open", "high", "low", "close"]].astype(float)


def score(h4, i, side, sl, tp, hold_bars, cbps):
    o, h, l, c = (h4[x].to_numpy() for x in ("open", "high", "low", "close"))
    atr = float(ic._atr(h4.iloc[: i + 1]).iloc[-1])
    e = o[i + 1]
    risk = sl * atr
    cr = 2 * cbps / 1e4 * e / risk
    stop, tgt = e - side * risk, e + side * tp * atr
    end = min(i + hold_bars, len(c) - 1)
    for j in range(i + 1, end + 1):
        if (l[j] <= stop) if side > 0 else (h[j] >= stop):
            return -1 - cr, "stop"
        if (h[j] >= tgt) if side > 0 else (l[j] <= tgt):
            return tp / sl - cr, "target"
    return side * (c[end] - e) / risk - cr, "time"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-market", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--after", help="only moments after this date (e.g. 2026-09-17, Jev's model build: unseen by it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="jev_h4_backtest.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8")) or {}
    jcfg = dict(((cfg.get("trading") or {}).get("jev_trader") or {}))
    jcfg["timeframe"] = "H4"
    jcfg["skip_symbols"] = []
    jev = JevTrader(jcfg, tempfile.mkdtemp(prefix="jev_h4_"))
    hold = int(round(float(jev.cfg["swing_hours"]) / 4))
    min_conf = float(jev.cfg["min_confidence"])

    jobs = []
    data = {}
    for sym in MARKETS:
        h4, d1 = load(sym)
        data[sym] = (h4, d1)
        idx = np.arange(260, len(h4) - hold - 1)
        if a.after:
            idx = idx[h4.index[idx] >= pd.Timestamp(a.after, tz="UTC")]
        rng = np.random.default_rng(sum(map(ord, sym)) + a.seed)
        for i in np.sort(rng.choice(idx, size=min(a.per_market, len(idx)), replace=False)):
            jobs.append((sym, int(i)))
    print(f"{len(jobs)} Jev calls, hold {hold} H4 bars, trades at confidence >= {min_conf}")

    def ask(job):
        sym, i = job
        h4, d1 = data[sym]
        t = h4.index[i] + pd.Timedelta(hours=4)                    # the moment the bar closes
        sub = h4.iloc[: i + 1].tail(400)
        dsub = d1[d1.index + pd.Timedelta(days=1) <= t].tail(400)
        f = sub.reset_index()
        f.columns = ["time", "open", "high", "low", "close"]
        desk = (f"Historical replay, {t:%a %Y-%m-%d %H:%M} UTC. Account flat, no open positions, no high-impact news due.")
        jev._down_until = 0.0
        try:
            d = jev.decide(sym + "m", f"H4:{i}", swing.brief(sub, dsub, sym), f, desk, float(ic._atr(sub).iloc[-1]))
        except Exception as exc:
            d = {"decision": "error", "confidence": 0.0, "reason": str(exc)[:160]}
        return sym, i, t, d

    rows = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for sym, i, t, d in ex.map(ask, jobs):
            h4 = data[sym][0]
            cb = mb.SPREAD_BPS.get(sym, 1.5) + 0.5
            side = {"buy": 1, "sell": -1}.get(d["decision"], 0)
            traded = side != 0 and float(d["confidence"]) >= min_conf
            r, how = (score(h4, i, side, *d["stops"], hold, cb) if traded else (0.0, None))
            nb, _ = score(h4, i, 1, 1.5, 2.4, hold, cb)
            ns, _ = score(h4, i, -1, 1.5, 2.4, hold, cb)
            rows.append({"symbol": sym, "time": str(t), "decision": d["decision"], "confidence": d["confidence"],
                         "option": d.get("option"), "traded": traded, "r": round(float(r), 3), "exit": how,
                         "random_side_r": round((nb + ns) / 2, 3), "reason": d.get("reason")})
            print(f"  {sym} {t:%Y-%m-%d %H:%M} {d['decision']:5} {float(d['confidence']):.2f} {d.get('option') or '':6}"
                  + (f" {how:6} {r:+.2f}R" if traded else ""))

    df = pd.DataFrame(rows)
    tr = df[df.traded]
    summ = {"calls": len(df), "errors": int((df.decision == "error").sum()), "trades": len(tr),
            "wins": int((tr.r > 0).sum()), "total_r": round(float(tr.r.sum()), 2),
            "avg_r": round(float(tr.r.mean()), 3) if len(tr) else None,
            "random_avg_r": round(float(df.random_side_r.mean()), 3),
            "by_market": {s: {"trades": int(len(g)), "total_r": round(float(g.r.sum()), 2)} for s, g in tr.groupby("symbol")},
            "by_option": {o: {"trades": int(len(g)), "total_r": round(float(g.r.sum()), 2)} for o, g in tr.groupby("option")}}
    with open(os.path.join(ROOT, "logs", a.out), "w", encoding="utf-8") as f:
        json.dump({"summary": summ, "rows": rows}, f, indent=1, default=str)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
