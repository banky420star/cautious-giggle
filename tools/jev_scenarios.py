"""Jev scenario run: real past moments, the desk brief with and without the TradingView voters, Jev's call scored.

For each market it picks historical M5 moments of five kinds (trend up, trend down, chop, a squeeze release,
a panic low the Williams Vix Fix flags), builds the same brief the live bot sends Jev (council votes on
M5/M15/H1/H4, Smart Money Concepts, a flat-account desk), and asks Jev twice: once with the classic council
only, once with the TradingView voters added. Each call is then scored against what price really did next,
with the live Jev rules: entry at the next bar's open, stop / target from trading.jev_trader.stops (M5 ATR),
8 h limit, a bar that touches both counts as the stop, spread charged, trade only at min_confidence.

Read-only for the bot: Jev's state lives in a scratch folder, nothing is sent to the broker.
Data: data/dukascopy/<SYM>_5m.parquet. Result: logs/jev_scenarios/<stamp>.json and .md.

    python tools/jev_scenarios.py [--symbols XAUUSDm EURUSDm ...] [--per-kind 1] [--dry]

--dry builds and scores the scenarios without calling Jev (no API cost). Each scenario costs 2 Jev calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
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
from Python import tv_strategies as tv  # noqa: E402
from Python.gemma_trader import JevTrader, council_brief  # noqa: E402

KINDS = ("trend up", "trend down", "chop", "squeeze release", "panic low")
DEFAULT_SYMBOLS = ["XAUUSDm", "EURUSDm", "GBPUSDm", "USDJPYm", "BTCUSDm"]
HOLD = 96            # 8 h of M5 bars
LOOKBACK = 1500      # bars of history the live bot votes on


def load(sym: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(ROOT, "data", "dukascopy", f"{sym}_5m.parquet"))
    df.index = pd.to_datetime(df["time"], utc=True)
    return df[["open", "high", "low", "close"]].astype(float).sort_index()


def session(ts: pd.Timestamp) -> str:
    h = ts.hour
    return "Asia" if h < 7 else "London" if h < 13 else "New York" if h < 21 else "late New York"


def pick(df: pd.DataFrame, per_kind: int, seed: int) -> list[tuple[str, int]]:
    """(kind, bar position) moments, spread over the history, each with LOOKBACK bars before and HOLD after."""
    c = df["close"]
    atr = ic._atr(df)
    gap = (ic._ema(c, 20) - ic._ema(c, 100)) / atr.replace(0, np.nan)
    tvv = tv.votes(df)
    sqz_on, _ = tv.squeeze_parts(df)
    release = sqz_on.shift(1, fill_value=False) & ~sqz_on & (tvv["squeeze"].abs() > 0.3)
    ok = np.zeros(len(df), bool)
    ok[LOOKBACK:len(df) - HOLD - 1] = True
    ok &= (df.index.day_of_week < 5) & (df.index.hour >= 1) & (df.index.hour < 21)
    masks = {"trend up": (gap > 1.5).to_numpy(), "trend down": (gap < -1.5).to_numpy(),
             "chop": (gap.abs() < 0.3).to_numpy() & (tvv["range_filter"] == 0).to_numpy(),
             "squeeze release": release.to_numpy(), "panic low": (tvv["vix_fix"] > 0).to_numpy()}
    rng = np.random.default_rng(seed)
    out, used = [], []
    for kind in KINDS:
        cand = np.flatnonzero(ok & masks[kind])
        rng.shuffle(cand)
        n = 0
        for i in cand:
            if all(abs(i - j) > 2 * HOLD for j in used):   # scenarios never overlap
                out.append((kind, int(i)))
                used.append(int(i))
                n += 1
                if n >= per_kind:
                    break
    return out


def outcome(df: pd.DataFrame, i: int, side: int, sl: float, tp: float, atr: float, cost_r: float) -> dict:
    """R made by a trade opened at bar i+1's open, live rules (worst case when a bar touches both)."""
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    entry = o[i + 1]
    stop, tgt = entry - side * sl * atr, entry + side * tp * atr
    for j in range(i + 1, min(i + 1 + HOLD, len(df))):
        hit_stop = l[j] <= stop if side > 0 else h[j] >= stop
        hit_tgt = h[j] >= tgt if side > 0 else l[j] <= tgt
        if hit_stop:
            return {"exit": "stop", "r": round(-1 - cost_r, 3), "bars": j - i}
        if hit_tgt:
            return {"exit": "target", "r": round(tp / sl - cost_r, 3), "bars": j - i}
    j = min(i + HOLD, len(df) - 1)
    return {"exit": "8h", "r": round(side * (c[j] - entry) / (sl * atr) - cost_r, 3), "bars": j - i}


def brief_for(m5: pd.DataFrame, with_tv: bool) -> tuple[str, dict]:
    ic.use_tradingview(with_tv)
    try:
        v = ic.votes_mtf(m5).iloc[-1].to_dict()
    finally:
        ic.use_tradingview(False)
    meta = {**ic.council_vote(v, {}), "votes": v, "assess": {}}
    return council_brief(meta, None), meta


def build(sym: str, per_kind: int, seed: int, sl: float, tp: float) -> list[dict]:
    df = load(sym)
    rows = []
    for kind, i in pick(df, per_kind, seed):
        m5 = df.iloc[i + 1 - LOOKBACK:i + 1]
        atr = float(ic._atr(m5).iloc[-1])
        cost_r = mb.SPREAD_BPS.get(mb.base(sym), 1.0) / 1e4 * float(m5["close"].iloc[-1]) / (sl * atr)
        m15 = ic.resample_ohlc(m5, 15).iloc[:-1]           # closed M15 bars only
        m15 = m15.reset_index().rename(columns={"time": "time"})
        m15.columns = ["time", "open", "high", "low", "close"]
        ts = df.index[i]
        desk = (f"Historical scenario replay. Account flat: no open positions of any trader. Equity 10,000, today's result 0. "
                f"Session: {session(ts)} ({ts:%a %H:%M} UTC). No high-impact news due. No track record on this market yet.")
        b_plain, meta_plain = brief_for(m5, False)
        b_tv, meta_tv = brief_for(m5, True)
        rows.append({"symbol": sym, "kind": kind, "time": ts.isoformat(), "i": i, "atr": atr, "cost_r": round(cost_r, 3),
                     "m15": m15, "desk": desk,
                     "brief": {"classic": b_plain, "tradingview": b_tv},
                     "council": {"classic": round(meta_plain["target"], 3), "tradingview": round(meta_tv["target"], 3)},
                     "tv_votes": {k: round(float(meta_tv["votes"][k]), 2) for k in tv.STRATEGIES},
                     "buy": outcome(df, i, +1, sl, tp, atr, cost_r), "sell": outcome(df, i, -1, sl, tp, atr, cost_r)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=DEFAULT_SYMBOLS)
    ap.add_argument("--per-kind", type=int, default=1, help="scenarios per kind per market")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry", action="store_true", help="no Jev calls: scenarios and outcomes only")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8")) or {}
    jcfg = dict(((cfg.get("trading") or {}).get("jev_trader") or {}))
    jev = JevTrader(jcfg, tempfile.mkdtemp(prefix="jev_scen_"))
    sl, tp = jev.stops_for(a.symbols[0])
    min_conf = float(jev.cfg["min_confidence"])

    rows = []
    for s in a.symbols:
        try:
            rows += build(s, a.per_kind, a.seed, sl, tp)
        except FileNotFoundError:
            print(f"skip {s}: no data/dukascopy file")
    print(f"{len(rows)} scenarios, stop {sl:g} / target {tp:g} ATR, trades at confidence >= {min_conf}")

    def ask(job):
        r, which = job
        jev._down_until = 0.0
        try:
            d = jev.decide(r["symbol"], r["time"], r["brief"][which], r["m15"], r["desk"], r["atr"])
        except Exception as exc:
            d = {"decision": "error", "confidence": 0.0, "reason": str(exc)[:200]}
        return r, which, d

    if not a.dry:
        jobs = [(r, w) for r in rows for w in ("classic", "tradingview")]
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for r, which, d in ex.map(ask, jobs):
                side = {"buy": 1, "sell": -1}.get(d["decision"], 0)
                traded = side != 0 and float(d["confidence"]) >= min_conf
                res = (r["buy"] if side > 0 else r["sell"]) if traded else None
                r.setdefault("jev", {})[which] = {"decision": d["decision"], "confidence": d["confidence"],
                                                  "reason": d["reason"], "traded": traded, "r": res["r"] if res else 0.0,
                                                  "exit": res["exit"] if res else None}
                print(f"  {r['symbol']:8} {r['kind']:15} {which:11} -> {d['decision']:5} {float(d['confidence']):.2f}"
                      + (f"  {res['exit']:6} {res['r']:+.2f}R" if res else ""))

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(ROOT, "logs", "jev_scenarios")
    os.makedirs(out_dir, exist_ok=True)
    clean = [{k: v for k, v in r.items() if k != "m15"} for r in rows]
    summary = {}
    for which in ("classic", "tradingview"):
        js = [r["jev"][which] for r in clean if "jev" in r and which in r["jev"]]
        tr = [j for j in js if j["traded"]]
        summary[which] = {"calls": len(js), "errors": sum(j["decision"] == "error" for j in js),
                          "trades": len(tr), "wins": int(sum(j["r"] > 0 for j in tr)),
                          "total_r": round(sum(j["r"] for j in tr), 2),
                          "avg_r": round(float(np.mean([j["r"] for j in tr])), 3) if tr else None}
    best = [max(r["buy"]["r"], r["sell"]["r"]) for r in clean]
    summary["hindsight_best_total_r"] = round(float(sum(b for b in best if b > 0)), 2)
    report = {"stamp": stamp, "stops": [sl, tp], "min_confidence": min_conf, "dry": a.dry,
              "summary": summary, "scenarios": clean}
    with open(os.path.join(out_dir, f"{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)

    lines = [f"# Jev scenario run {stamp}", "",
             f"Stop {sl:g} / target {tp:g} M5 ATR, 8 h limit, trades at confidence >= {min_conf}. Costs included.", "",
             "| Brief | Calls | Errors | Trades | Wins | Total R | Avg R |", "|---|---|---|---|---|---|---|"]
    for which in ("classic", "tradingview"):
        s = summary[which]
        avg = "" if s["avg_r"] is None else f"{s['avg_r']:+.3f}"
        lines.append(f"| {which} | {s['calls']} | {s['errors']} | {s['trades']} | {s['wins']} | {s['total_r']:+.2f} | {avg} |")
    lines += ["", "| Market | Kind | Time (UTC) | Council classic / +TV | Buy would make | Sell would make | Jev classic | Jev +TV |",
              "|---|---|---|---|---|---|---|---|"]
    for r in clean:
        def cell(w):
            j = (r.get("jev") or {}).get(w)
            if not j:
                return "-"
            return f"{j['decision']} {float(j['confidence']):.2f}" + (f" → {j['r']:+.2f}R" if j["traded"] else "")
        lines.append(f"| {r['symbol']} | {r['kind']} | {r['time'][:16]} | {r['council']['classic']:+.2f} / {r['council']['tradingview']:+.2f} | "
                     f"{r['buy']['r']:+.2f}R ({r['buy']['exit']}) | {r['sell']['r']:+.2f}R ({r['sell']['exit']}) | {cell('classic')} | {cell('tradingview')} |")
    with open(os.path.join(out_dir, f"{stamp}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=1, default=str))
    print(f"report: logs/jev_scenarios/{stamp}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
