"""Profitability of the TradingView voters (and the classic ones) on M5, M15, H1, H4 and D1, plus Jev deciding.

Every strategy is traded on its own, on each timeframe, with the same bracket Jev's live trades use scaled to
that timeframe: entry at the next bar's open when the vote turns on (|vote| > 0.3, new side), stop SL x ATR(14),
target TP x ATR(14), closed at market after HOLD bars, one position at a time, a bar that touches both counts as
the stop, spread + slippage charged on entry and exit. Results are in R (1R = the stop distance).

Baselines: random entries with the same count, side mix and bracket (95th percentile of 200 runs), so "the
bracket is good" is not mistaken for "the entry has an edge". Every result is also split into first / second
half of the history: no parameters are tuned, but an edge that lives in one half only is not an edge.

--jev N  also lets Jev make the decision on N moments per market per timeframe: he reads that timeframe's
classic + TradingView votes (the same council brief the live bot sends him) and picks buy / sell / hold; his
calls are scored with the same bracket. Costs 1 API call per moment.

Data: data/exness_cache/<SYM>_M5.npy (~17 months; M15 / H1 / H4 resampled from it), data/daily/<SYM>_D1.csv
(2003 on). Result: logs/tv_profit_test/<stamp>.json and .md.

    python tools/tv_profit_test.py [--symbols XAUUSD GBPUSD ...] [--tfs M5 M15 H1 H4 D1] [--jev 10]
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

SL, TP = 1.5, 2.4                      # in ATR(14) of the timeframe: Jev's live reward/risk of 1.6
HOLD = {"M5": 96, "M15": 32, "H1": 24, "H4": 18, "D1": 10}
MINUTES = {"M5": 5, "M15": 15, "H1": 60, "H4": 240}
ON = 0.3
SLIP_BPS = 0.5
CLASSIC = [k for k in ic.STRATEGIES if k not in tv.STRATEGIES]


def load(sym: str, tf: str) -> pd.DataFrame:
    if tf == "D1":
        d = pd.read_csv(os.path.join(ROOT, "data", "daily", f"{sym}_D1.csv"))
        d.index = pd.to_datetime(d["date"], utc=True)
        return d[["open", "high", "low", "close"]].astype(float)
    a = np.load(os.path.join(ROOT, "data", "exness_cache", f"{sym}_M5.npy"), allow_pickle=True)
    d = pd.DataFrame(a).drop_duplicates("time").sort_values("time")
    d.index = pd.to_datetime(d["time"], unit="s", utc=True)
    d = d[["open", "high", "low", "close"]].astype(float)
    return d if tf == "M5" else ic.resample_ohlc(d, MINUTES[tf])


def cost_bps(sym: str) -> float:
    return mb.SPREAD_BPS.get(sym, 1.5) + SLIP_BPS


def outcomes(df, hold, cbps) -> dict:
    """R and exit bar of a long and of a short signalled on EVERY bar (opened at the next bar's open), vectorised:
    walks the hold window one offset at a time over all bars at once. A bar touching both is the stop."""
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    atr = ic._atr(df).to_numpy()
    n = len(c)
    e = np.r_[o[1:], np.nan]
    risk = SL * atr
    cr = 2 * cbps / 1e4 * e / risk
    out = {}
    for side in (1, -1):
        stop, tgt = e - side * risk, e + side * TP * atr
        r = np.full(n, np.nan)
        ex = np.full(n, -1)
        open_ = np.isfinite(e) & np.isfinite(risk) & (risk > 0)
        for k in range(1, hold + 1):
            j = np.arange(n) + k
            ok = open_ & (j < n)
            if not ok.any():
                break
            jj = np.minimum(j, n - 1)
            hs = ok & ((l[jj] <= stop) if side > 0 else (h[jj] >= stop))
            ht = ok & ~hs & ((h[jj] >= tgt) if side > 0 else (l[jj] <= tgt))
            r[hs], ex[hs] = -1 - cr[hs], jj[hs]
            r[ht], ex[ht] = TP / SL - cr[ht], jj[ht]
            open_ &= ~(hs | ht)
        end = np.minimum(np.arange(n) + hold, n - 1)
        rest = open_
        r[rest] = side * (c[end[rest]] - e[rest]) / risk[rest] - cr[rest]
        ex[rest] = end[rest]
        out[side] = (r, ex)
    return out


def run(oc, vote) -> list[tuple[int, int, float]]:
    """[(signal bar, side, R)] for one strategy: enters when the vote turns on, one trade at a time."""
    s = np.where(vote > ON, 1, np.where(vote < -ON, -1, 0))
    prev = np.r_[0, s[:-1]]
    trades, free = [], 0
    for i in np.flatnonzero((s != 0) & (s != prev)):
        if i < 250 or i < free:
            continue
        r, ex = oc[int(s[i])]
        if not np.isfinite(r[i]):
            continue
        trades.append((int(i), int(s[i]), float(r[i])))
        free = int(ex[i]) + 1
    return trades


def stats(trades, n_bars) -> dict:
    if not trades:
        return {"trades": 0}
    r = np.array([t[2] for t in trades])
    half = n_bars // 2
    a = [t[2] for t in trades if t[0] < half]
    b = [t[2] for t in trades if t[0] >= half]
    gain, loss = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumsum(r)
    return {"trades": len(r), "win": round(float((r > 0).mean()), 3), "avg_r": round(float(r.mean()), 3),
            "total_r": round(float(r.sum()), 1), "pf": round(float(gain / loss), 2) if loss > 0 else None,
            "max_dd_r": round(float((np.maximum.accumulate(eq) - eq).max()), 1),
            "first_half_r": round(float(sum(a)), 1), "second_half_r": round(float(sum(b)), 1)}


def random_p95(oc, trades, runs=300, seed=1) -> float | None:
    """95th percentile of total R from random entries with the same count and side mix."""
    if len(trades) < 5:
        return None
    rl, rs_ = oc[1][0], oc[-1][0]
    n = len(rl)
    rng = np.random.default_rng(seed)
    sides = np.array([t[1] for t in trades])
    tot = []
    for _ in range(runs):
        idx = rng.choice(np.arange(250, n - 2), size=min(len(trades), n - 252), replace=False)
        sd = rng.permutation(sides)[:len(idx)]
        r = np.where(sd > 0, rl[idx], rs_[idx])
        tot.append(np.nansum(r))
    return round(float(np.percentile(tot, 95)), 1)


# --------------------------------------------------------------------------- Jev deciding
def jev_moments(df, votes, n, seed) -> list[int]:
    """n bars spread over the history where at least two voters have a view (Jev is asked when something is on)."""
    active = (votes.abs() > ON).sum(axis=1).to_numpy() >= 2
    cand = np.flatnonzero(active)
    cand = cand[(cand >= 250) & (cand < len(df) - 2)]
    if not len(cand):
        return []
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    return [int(i) for i in picks]


def jev_brief(votes_row: dict, tf: str) -> str:
    from Python.gemma_trader import council_brief
    meta = {**ic.council_vote(votes_row, {}), "votes": votes_row, "assess": {}}
    return f"All readings are on {tf} bars.\n" + council_brief(meta, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=["XAUUSD", "XAGUSD", "GBPUSD", "USDJPY", "BTCUSD"])
    ap.add_argument("--tfs", nargs="*", default=["M5", "M15", "H1", "H4", "D1"])
    ap.add_argument("--jev", type=int, default=0, help="moments per market per timeframe for Jev to decide (API calls)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    jev = None
    if a.jev:
        from Python.gemma_trader import JevTrader
        cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8")) or {}
        jev = JevTrader(dict(((cfg.get("trading") or {}).get("jev_trader") or {})), tempfile.mkdtemp(prefix="jev_tf_"))
        min_conf = float(jev.cfg["min_confidence"])

    ic.use_tradingview(True)
    results, jobs, frames = [], [], {}
    for sym in a.symbols:
        for tf in a.tfs:
            try:
                df = load(sym, tf)
            except (OSError, KeyError) as exc:
                print(f"skip {sym} {tf}: {exc}")
                continue
            if tf == "D1":
                df = df[df.index >= "2010-01-01"]
            v = ic.votes(df)
            hold, cb = HOLD[tf], cost_bps(sym)
            oc = outcomes(df, hold, cb)
            frames[(sym, tf)] = (df, v, oc)
            span = f"{df.index[0]:%Y-%m-%d}..{df.index[-1]:%Y-%m-%d}"
            for name in v.columns:
                tr = run(oc, v[name].to_numpy())
                st = stats(tr, len(df))
                st["random_p95_r"] = random_p95(oc, tr) if st["trades"] else None
                results.append({"symbol": sym, "tf": tf, "strategy": name, "tv": name in tv.STRATEGIES,
                                "bars": len(df), "span": span, **st})
            print(f"{sym} {tf}: {len(df)} bars {span}")
            if jev is not None:
                for i in jev_moments(df, v, a.jev, seed=hash((sym, tf)) % 2**32):
                    jobs.append((sym, tf, i))
    ic.use_tradingview(False)

    jev_rows = []
    if jobs:
        print(f"asking Jev {len(jobs)} times")

        def ask(job):
            sym, tf, i = job
            df, v, _ = frames[(sym, tf)]
            row = {k: float(x) for k, x in v.iloc[i].items()}
            desk = (f"Historical replay on {tf} bars, {df.index[i]:%a %Y-%m-%d %H:%M} UTC. Account flat, no open positions, "
                    f"no high-impact news due. The trade is held up to {HOLD[tf]} {tf} bars.")
            jev._down_until = 0.0
            sub = df.iloc[: i + 1]
            m15 = sub.reset_index()
            m15.columns = ["time", "open", "high", "low", "close"]
            atr = float(ic._atr(sub).iloc[-1])
            try:
                d = jev.decide(sym + "m", str(df.index[i]), jev_brief(row, tf), m15.tail(600), desk, atr * SL / 4.0)
            except Exception as exc:
                d = {"decision": "error", "confidence": 0.0, "reason": str(exc)[:160]}
            return sym, tf, i, d

        with cf.ThreadPoolExecutor(a.workers) as ex:
            for sym, tf, i, d in ex.map(ask, jobs):
                df, _, oc = frames[(sym, tf)]
                side = {"buy": 1, "sell": -1}.get(d["decision"], 0)
                traded = side != 0 and float(d["confidence"]) >= min_conf
                r = float(oc[side][0][i]) if traded else 0.0
                best = max(float(oc[1][0][i]), float(oc[-1][0][i]))
                jev_rows.append({"symbol": sym, "tf": tf, "time": str(df.index[i]), "decision": d["decision"],
                                 "confidence": d["confidence"], "traded": traded, "r": round(float(r), 3),
                                 "best_side_r": round(float(best), 3)})
                print(f"  {sym:7} {tf:4} {df.index[i]:%Y-%m-%d %H:%M} {d['decision']:5} {float(d['confidence']):.2f}"
                      + (f" {r:+.2f}R" if traded else ""))

    # ------------------------------------------------------------------ summaries
    res = pd.DataFrame(results)
    res = res[res["trades"] > 0].copy()
    res["beats_random"] = res["total_r"] > res["random_p95_r"].fillna(np.inf)
    res["both_halves_up"] = (res["first_half_r"] > 0) & (res["second_half_r"] > 0)
    by_tf = (res.groupby(["strategy", "tf"])
             .agg(markets=("symbol", "count"), up=("total_r", lambda x: int((x > 0).sum())),
                  total_r=("total_r", "sum"), trades=("trades", "sum"), beats_random=("beats_random", "sum"),
                  both_halves=("both_halves_up", "sum"))
             .reset_index())
    by_tf["avg_r"] = (by_tf["total_r"] / by_tf["trades"]).round(3)
    by_tf["tv"] = by_tf["strategy"].isin(list(tv.STRATEGIES))
    robust = by_tf[(by_tf["up"] >= np.ceil(0.6 * by_tf["markets"])) & (by_tf["avg_r"] > 0)
                   & (by_tf["beats_random"] >= 1) & (by_tf["both_halves"] >= 1)].sort_values("avg_r", ascending=False)

    jev_sum = {}
    if jev_rows:
        jr = pd.DataFrame(jev_rows)
        for tf, g in jr.groupby("tf"):
            t = g[g["traded"]]
            jev_sum[tf] = {"asked": len(g), "errors": int((g["decision"] == "error").sum()), "trades": len(t),
                           "wins": int((t["r"] > 0).sum()), "total_r": round(float(t["r"].sum()), 2),
                           "avg_r": round(float(t["r"].mean()), 3) if len(t) else None,
                           "hindsight_best_r": round(float(g["best_side_r"].clip(lower=0).sum()), 1)}

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(ROOT, "logs", "tv_profit_test")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump({"stamp": stamp, "bracket": {"sl_atr": SL, "tp_atr": TP, "hold_bars": HOLD, "on": ON, "slip_bps": SLIP_BPS},
                   "results": results, "jev": jev_rows, "jev_summary": jev_sum}, f, indent=1, default=str)

    L = [f"# TradingView voters: profitability by timeframe ({stamp})", "",
         f"Bracket: stop {SL} ATR, target {TP} ATR of the timeframe, hold {HOLD}. Spread + {SLIP_BPS} bps slippage each way.", "",
         "## Robust (up on >= 60% of markets, avg R > 0, beats random somewhere, up in both halves somewhere)", "",
         "| Strategy | TF | TV | Markets up | Trades | Total R | Avg R | Beats random | Both halves up |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, r in robust.iterrows():
        L.append(f"| {r.strategy} | {r.tf} | {'yes' if r.tv else ''} | {r.up}/{r.markets} | {r.trades} | {r.total_r:+.1f} | "
                 f"{r.avg_r:+.3f} | {int(r.beats_random)} | {int(r.both_halves)} |")
    if robust.empty:
        L.append("| none | | | | | | | | |")
    L += ["", "## Every TradingView voter by timeframe (all markets summed)", "",
          "| Strategy | " + " | ".join(a.tfs) + " |", "|---|" + "---|" * len(a.tfs)]
    for name in tv.STRATEGIES:
        cells = []
        for tf in a.tfs:
            g = by_tf[(by_tf.strategy == name) & (by_tf.tf == tf)]
            cells.append("-" if g.empty else f"{g.total_r.iloc[0]:+.0f}R ({g.up.iloc[0]}/{g.markets.iloc[0]} up)")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## Classic voters for comparison", "", "| Strategy | " + " | ".join(a.tfs) + " |", "|---|" + "---|" * len(a.tfs)]
    for name in CLASSIC:
        cells = []
        for tf in a.tfs:
            g = by_tf[(by_tf.strategy == name) & (by_tf.tf == tf)]
            cells.append("-" if g.empty else f"{g.total_r.iloc[0]:+.0f}R ({g.up.iloc[0]}/{g.markets.iloc[0]} up)")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    if jev_sum:
        L += ["", "## Jev deciding (reads that timeframe's classic + TradingView votes)", "",
              "| TF | Asked | Errors | Trades | Wins | Total R | Avg R | Hindsight best R |", "|---|---|---|---|---|---|---|---|"]
        for tf in a.tfs:
            s = jev_sum.get(tf)
            if s:
                avg = "" if s["avg_r"] is None else f"{s['avg_r']:+.3f}"
                L.append(f"| {tf} | {s['asked']} | {s['errors']} | {s['trades']} | {s['wins']} | {s['total_r']:+.2f} | {avg} | {s['hindsight_best_r']:+.1f} |")
    with open(os.path.join(out, f"{stamp}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nreport: logs/tv_profit_test/{stamp}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
