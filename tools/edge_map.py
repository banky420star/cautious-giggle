"""Edge map: which entry, which exit, on which market, timeframe and time of day made money, and does it repeat.

User 2026-11-29: backtest per timeframe, line per symbol, by time of day; for each entry strategy, did it go into
profit, by how much and with what settings, and is it repeatable; the same for exit strategies; then combine them
into working models that Jev uses as weights for his decisions.

1. ENTRIES  Every council voter (classic + TradingView) is an entry, in 4 settings: vote threshold 0.3 or 0.6,
            and follow the vote or fade it. A trade opens at the next bar's open when the vote turns on.
            Entries are scored with one neutral exit (stop 1.5 ATR, target 2.4 ATR, the timeframe's hold) and split
            by the session the trade opens in (UTC): asia 00-07, london 07-12, overlap 12-16, newyork 16-21,
            late 21-24 (D1 has none). Each cell is also compared with a random entry in the same session and side
            (the average of every bar there), so "gold went up in London" is not mistaken for an entry edge.
2. EXITS    22 exit settings (fixed stop/target grid, time exits, breakeven at +1R, ATR trailing stops) applied to
            the entries that passed step 1.
3. MODELS   Walk-forward: everything is chosen on the first 70% of each market's history (TRAIN) and then run,
            unchanged, on the last 30% (HOLDOUT). An entry passes TRAIN with >= 20 trades, avg >= +0.05R, t >= 2,
            beats random in its session, and up in at least 2 of 3 train folds. Its best exit is picked on TRAIN.
            A model is "working" when it is also up on HOLDOUT (>= 8 trades). Its weight for Jev:
            min(1, avg R / 0.3) x min(1, trades / 60), from TRAIN + HOLDOUT together.

Thousands of cells are tested, so some pass TRAIN by luck: the share of TRAIN passes that stay up on HOLDOUT is the
honest repeatability number (luck alone gives about half). The HOLDOUT filter itself is a second selection, so the
live demo is the final test of the published models.

Costs: spread (meta_brain.SPREAD_BPS, else 1.5 bps) + 0.5 bps slippage, in and out. A bar touching stop and target
counts as the stop. Stops fill at the stop price (gaps are not modelled).

Data: data/exness_cache/<SYM>_M5.npy (~16 months, M15/H1/H4 resampled), data/daily/<SYM>_D1.csv (2010 on).
EURUSD and USDCHF have only ~1 month of M5 cached, so they run on D1 only.

    python tools/edge_map.py [--symbols ...] [--tfs M5 M15 H1 H4 D1] [--workers 8]
Results: logs/edge_map/<stamp>/ (entries.csv, exits.csv, models.csv, summary.json, report.md) and
logs/jev_models.json (what Jev reads: Python/edge_models.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Python import indicator_council as ic  # noqa: E402
from Python import meta_brain as mb  # noqa: E402

MINUTES = {"M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}
HOLD = {"M5": 96, "M15": 32, "H1": 24, "H4": 18, "D1": 10}        # 8 h, 8 h, 1 day, 3 days, 2 weeks
SESSIONS = [("asia", 0, 7), ("london", 7, 12), ("overlap", 12, 16), ("newyork", 16, 21), ("late", 21, 24)]
SETTINGS = [(0.3, 1), (0.6, 1), (0.3, -1), (0.6, -1)]              # (vote threshold, +1 follow / -1 fade)
TRAIN = 0.70
SLIP_BPS = 0.5
MARKETS = ["XAUUSD", "XAGUSD", "BTCUSD", "ETHUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "EURJPY",
           "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY", "EURGBP", "EURCHF", "EURAUD", "EURCAD", "GBPAUD",
           "GBPCHF", "AUDCAD", "AUDNZD", "NZDCAD", "USOIL", "UKOIL", "EURUSD", "USDCHF"]


def exits() -> list[dict]:
    """The exit settings: id, stop / target in ATR, hold in units of the timeframe's default, breakeven, trail."""
    ex = []
    for sl in (1.0, 1.5, 2.0, 3.0):
        for tp in (1.0, 1.6, 2.4, 4.0):
            ex.append({"id": f"sl{sl:g}_tp{tp:g}", "kind": "fixed", "sl": sl, "tp": tp, "hold": 1.0})
    ex.append({"id": "sl1.5_tp2.4_halfhold", "kind": "time", "sl": 1.5, "tp": 2.4, "hold": 0.5})
    ex.append({"id": "sl3_time", "kind": "time", "sl": 3.0, "tp": None, "hold": 1.0})
    ex.append({"id": "sl1.5_tp2.4_be1", "kind": "breakeven", "sl": 1.5, "tp": 2.4, "hold": 1.0, "be": 1.0})
    ex.append({"id": "sl1.5_tp4_be1", "kind": "breakeven", "sl": 1.5, "tp": 4.0, "hold": 1.0, "be": 1.0})
    ex.append({"id": "sl2_trail2", "kind": "trail", "sl": 2.0, "tp": None, "hold": 1.0, "trail": 2.0})
    ex.append({"id": "sl2_trail3", "kind": "trail", "sl": 2.0, "tp": None, "hold": 1.0, "trail": 3.0})
    return ex


EXITS = exits()
NEUTRAL = "sl1.5_tp2.4"


# --------------------------------------------------------------------------- data
def load(sym: str, tf: str) -> pd.DataFrame | None:
    if tf == "D1":
        p = os.path.join(ROOT, "data", "daily", f"{sym}_D1.csv")
        if not os.path.exists(p):
            return None
        d = pd.read_csv(p)
        d.index = pd.to_datetime(d["date"], utc=True)
        d = d[["open", "high", "low", "close"]].astype(float)
        return d[d.index >= "2010-01-01"]
    p = os.path.join(ROOT, "data", "exness_cache", f"{sym}_M5.npy")
    if not os.path.exists(p):
        return None
    d = pd.DataFrame(np.load(p, allow_pickle=True)).drop_duplicates("time").sort_values("time")
    if len(d) < 30000:                      # ~1 month cached: too short for a train / holdout split
        return None
    d.index = pd.to_datetime(d["time"], unit="s", utc=True)
    d = d[["open", "high", "low", "close"]].astype(float)
    return d if tf == "M5" else ic.resample_ohlc(d, MINUTES[tf])


def cost_bps(sym: str) -> float:
    return mb.SPREAD_BPS.get(sym, 1.5) + SLIP_BPS


def session_of(index: pd.DatetimeIndex, tf: str) -> np.ndarray:
    if tf == "D1":
        return np.array(["day"] * len(index), dtype=object)
    hour = (index + pd.Timedelta(minutes=MINUTES[tf])).hour.to_numpy()       # trades open when the bar closes
    out = np.empty(len(index), dtype=object)
    for name, a, b in SESSIONS:
        out[(hour >= a) & (hour < b)] = name
    return out


# --------------------------------------------------------------------------- exits, vectorised over every bar
def simulate(df: pd.DataFrame, atr: np.ndarray, ex: dict, hold: int, cbps: float) -> dict:
    """R and exit bar of a long and a short opened at the next bar's open after EVERY bar, for one exit setting."""
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(c)
    hold = max(1, int(round(hold * ex["hold"])))
    e = np.r_[o[1:], np.nan]
    risk = ex["sl"] * atr
    cr = 2 * cbps / 1e4 * e / risk
    idx = np.arange(n)
    out = {}
    for side in (1, -1):
        stop = e - side * risk
        tgt = e + side * ex["tp"] * atr if ex.get("tp") else None
        best = e.copy()
        r = np.full(n, np.nan)
        xb = np.full(n, -1)
        alive = np.isfinite(e) & np.isfinite(risk) & (risk > 0)
        for k in range(1, hold + 1):
            j = idx + k
            ok = alive & (j < n)
            if not ok.any():
                break
            jj = np.minimum(j, n - 1)
            hs = ok & ((l[jj] <= stop) if side > 0 else (h[jj] >= stop))
            r[hs] = side * (stop[hs] - e[hs]) / risk[hs] - cr[hs]
            xb[hs] = jj[hs]
            done = hs
            if tgt is not None:
                ht = ok & ~hs & ((h[jj] >= tgt) if side > 0 else (l[jj] <= tgt))
                r[ht] = ex["tp"] / ex["sl"] - cr[ht]
                xb[ht] = jj[ht]
                done = done | ht
            alive &= ~done
            live = ok & ~done
            best = np.where(live, np.maximum(best, h[jj]) if side > 0 else np.minimum(best, l[jj]), best)
            if ex.get("be"):
                hit = live & (side * (best - e) >= ex["be"] * risk)
                stop = np.where(hit, np.maximum(stop, e) if side > 0 else np.minimum(stop, e), stop)
            if ex.get("trail"):
                trail = best - side * ex["trail"] * atr
                stop = np.where(live, np.maximum(stop, trail) if side > 0 else np.minimum(stop, trail), stop)
        end = np.minimum(idx + hold, n - 1)
        r[alive] = side * (c[end[alive]] - e[alive]) / risk[alive] - cr[alive]
        xb[alive] = end[alive]
        out[side] = (r, xb)
    return out


# --------------------------------------------------------------------------- entries
def events(vote: np.ndarray, on: float, mode: int) -> tuple[np.ndarray, np.ndarray]:
    """Bars where the vote turns on (new side) and the side traded (followed or faded)."""
    s = np.where(vote > on, 1, np.where(vote < -on, -1, 0))
    prev = np.r_[0, s[:-1]]
    i = np.flatnonzero((s != 0) & (s != prev))
    i = i[i >= 250]
    return i, s[i] * mode


def take(ev_i: np.ndarray, ev_s: np.ndarray, oc: dict) -> np.ndarray:
    """One trade at a time: [(bar, side, R)] as an array."""
    out, free = [], 0
    for i, s in zip(ev_i, ev_s):
        if i < free:
            continue
        r, xb = oc[int(s)]
        if not np.isfinite(r[i]):
            continue
        out.append((i, s, r[i]))
        free = xb[i] + 1
    return np.array(out, dtype=float).reshape(-1, 3)


def cell(r: np.ndarray) -> dict:
    n = len(r)
    if not n:
        return {"trades": 0, "total_r": 0.0, "avg_r": None, "win": None, "t": None}
    sd = r.std(ddof=1) if n > 1 else 0.0
    return {"trades": n, "total_r": round(float(r.sum()), 2), "avg_r": round(float(r.mean()), 3),
            "win": round(float((r > 0).mean()), 3), "t": round(float(r.mean() / sd * np.sqrt(n)), 2) if sd > 0 else None}


def study(job: tuple[str, str]) -> dict:
    """Entries, exits and models for one market on one timeframe."""
    sym, tf = job
    df = load(sym, tf)
    if df is None or len(df) < 600:
        return {"symbol": sym, "tf": tf, "skipped": "no data"}
    ic.use_tradingview(True)
    v = ic.votes(df)
    ic.use_tradingview(False)
    atr = ic._atr(df).to_numpy()
    cb = cost_bps(sym)
    n = len(df)
    cut = int(n * TRAIN)
    folds = np.array_split(np.arange(250, cut), 3)
    sess = session_of(df.index, tf)
    sess_names = ["day"] if tf == "D1" else [s[0] for s in SESSIONS]
    sims = {ex["id"]: simulate(df, atr, ex, HOLD[tf], cb) for ex in EXITS}
    neutral = sims[NEUTRAL]
    # random-entry average per session, side, part (train / holdout), with the neutral exit
    base = {}
    part = np.where(np.arange(n) < cut, "train", "holdout")
    for s_name in sess_names:
        for side in (1, -1):
            for p in ("train", "holdout"):
                m = (sess == s_name) & (part == p) & np.isfinite(neutral[side][0])
                m[:250] = False
                base[(s_name, side, p)] = float(np.nanmean(neutral[side][0][m])) if m.any() else 0.0
    span = {"from": str(df.index[0].date()), "to": str(df.index[-1].date()), "cut": str(df.index[cut].date()), "bars": n}

    entries, exit_rows, models = [], [], []
    for name in v.columns:
        vote = v[name].to_numpy()
        for on, mode in SETTINGS:
            setting = f"{'follow' if mode > 0 else 'fade'}@{on:g}"
            ev_i, ev_s = events(vote, on, mode)
            if not len(ev_i):
                continue
            tr = take(ev_i, ev_s, neutral)
            if not len(tr):
                continue
            bars, sides, rr = tr[:, 0].astype(int), tr[:, 1].astype(int), tr[:, 2]
            t_sess = sess[bars]
            is_tr = bars < cut
            for s_name in sess_names + (["all"] if tf != "D1" else []):
                m_s = np.ones(len(bars), bool) if s_name == "all" else (t_sess == s_name)
                if not m_s.any():
                    continue
                row = {"symbol": sym, "tf": tf, "entry": name, "setting": setting, "session": s_name}
                for p, mp in (("train", is_tr), ("holdout", ~is_tr)):
                    m = m_s & mp
                    st = cell(rr[m])
                    if s_name == "all":
                        rnd = float(np.mean([base[(t_sess[k], sides[k], p)] for k in np.flatnonzero(m)])) if m.any() else 0.0
                    else:
                        rnd = float(np.mean([base[(s_name, sd, p)] for sd in sides[m]])) if m.any() else 0.0
                    row.update({f"{p}_{k}": x for k, x in st.items()})
                    row[f"{p}_random_avg_r"] = round(rnd, 3)
                fold_up = sum(1 for f in folds if (m_s & np.isin(bars, f)).sum() and rr[m_s & np.isin(bars, f)].sum() > 0)
                row["train_folds_up"] = fold_up
                row["passed_train"] = bool(row["train_trades"] >= 20 and (row["train_avg_r"] or 0) >= 0.05
                                           and (row["train_t"] or 0) >= 2.0 and (row["train_avg_r"] or 0) > row["train_random_avg_r"]
                                           and fold_up >= 2 and s_name != "all")
                entries.append(row)
                if not row["passed_train"]:
                    continue
                # ---------------------------------------------------------- exits for this entry, chosen on TRAIN
                ex_scores = []
                for ex in EXITS:
                    trx = take(ev_i, ev_s, sims[ex["id"]])
                    if not len(trx):
                        continue
                    b2 = trx[:, 0].astype(int)
                    m2 = sess[b2] == s_name if s_name != "all" else np.ones(len(b2), bool)
                    a_tr, a_ho = trx[m2 & (b2 < cut), 2], trx[m2 & (b2 >= cut), 2]
                    xr = {"symbol": sym, "tf": tf, "entry": name, "setting": setting, "session": s_name, "exit": ex["id"],
                          "exit_kind": ex["kind"], **{f"train_{k}": x for k, x in cell(a_tr).items()},
                          **{f"holdout_{k}": x for k, x in cell(a_ho).items()}}
                    exit_rows.append(xr)
                    if xr["train_trades"] >= 20:
                        ex_scores.append((xr["train_avg_r"], ex, xr))
                if not ex_scores:
                    continue
                _, best_ex, bx = max(ex_scores, key=lambda z: z[0])
                tot_n = bx["train_trades"] + bx["holdout_trades"]
                tot_r = bx["train_total_r"] + bx["holdout_total_r"]
                avg_all = tot_r / tot_n if tot_n else 0.0
                working = bool(bx["holdout_trades"] >= 8 and (bx["holdout_avg_r"] or 0) > 0)
                models.append({"symbol": sym, "tf": tf, "session": s_name, "entry": name, "setting": setting,
                               "exit": best_ex["id"], "sl_atr": best_ex["sl"], "tp_atr": best_ex.get("tp"),
                               "hold_bars": max(1, int(round(HOLD[tf] * best_ex["hold"]))),
                               "breakeven_r": best_ex.get("be"), "trail_atr": best_ex.get("trail"),
                               "train_trades": bx["train_trades"], "train_avg_r": bx["train_avg_r"], "train_t": bx["train_t"],
                               "holdout_trades": bx["holdout_trades"], "holdout_avg_r": bx["holdout_avg_r"],
                               "holdout_total_r": bx["holdout_total_r"],
                               "neutral_holdout_avg_r": row["holdout_avg_r"], "working": working,
                               "weight": round(min(1.0, max(0.0, avg_all) / 0.3) * min(1.0, tot_n / 60), 3) if working else 0.0,
                               "avg_r_all": round(avg_all, 3)})
    return {"symbol": sym, "tf": tf, "span": span, "entries": entries, "exits": exit_rows, "models": models}


# --------------------------------------------------------------------------- report
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=MARKETS)
    ap.add_argument("--tfs", nargs="*", default=["M5", "M15", "H1", "H4", "D1"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(s, tf) for s in a.symbols for tf in a.tfs]
    # biggest jobs first so the pool stays busy
    jobs.sort(key=lambda j: ["D1", "H4", "H1", "M15", "M5"].index(j[1]), reverse=True)
    res, spans = [], {}
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for out in ex.map(study, jobs):
            if out.get("skipped"):
                print(f"  skip {out['symbol']} {out['tf']}: {out['skipped']}")
                continue
            res.append(out)
            spans[f"{out['symbol']} {out['tf']}"] = out["span"]
            print(f"  {out['symbol']:7} {out['tf']:4} {out['span']['bars']:7} bars  passed {sum(e['passed_train'] for e in out['entries']):3}"
                  f"  working {sum(m['working'] for m in out['models']):3}", flush=True)
    E = pd.DataFrame([e for o in res for e in o["entries"]])
    X = pd.DataFrame([e for o in res for e in o["exits"]])
    M = pd.DataFrame([m for o in res for m in o["models"]])
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(ROOT, "logs", "edge_map", stamp)
    os.makedirs(out_dir, exist_ok=True)
    E.to_csv(os.path.join(out_dir, "entries.csv"), index=False)
    X.to_csv(os.path.join(out_dir, "exits.csv"), index=False)
    M.to_csv(os.path.join(out_dir, "models.csv"), index=False)

    passed = E[E.passed_train]
    rep = {"cells_tested": int((E.session != "all").sum()), "passed_train": len(passed),
           "passed_and_up_on_holdout_neutral": int((passed.holdout_trades >= 8).sum() and
                                                   ((passed.holdout_trades >= 8) & (passed.holdout_avg_r > 0)).sum()),
           "passed_with_holdout_trades": int((passed.holdout_trades >= 8).sum()),
           "models": len(M), "working_models": int(M.working.sum()) if len(M) else 0}
    rep["repeat_rate"] = round(rep["passed_and_up_on_holdout_neutral"] / rep["passed_with_holdout_trades"], 3) \
        if rep["passed_with_holdout_trades"] else None
    # per timeframe: all entry cells vs passes, train and holdout
    by_tf = {}
    for tf, g in E[E.session != "all"].groupby("tf"):
        p = g[g.passed_train]
        ph = p[p.holdout_trades >= 8]
        by_tf[tf] = {"cells": len(g), "avg_train_r_all_cells": round(float(g.train_total_r.sum() / max(1, g.train_trades.sum())), 3),
                     "passed": len(p), "passed_holdout_up": int((ph.holdout_avg_r > 0).sum()), "passed_with_holdout": len(ph),
                     "passed_holdout_avg_r": round(float(ph.holdout_total_r.sum() / max(1, ph.holdout_trades.sum())), 3) if len(ph) else None}
    rep["by_tf"] = by_tf
    by_sess = {}
    for s, g in E[(E.session != "all")].groupby("session"):
        p = g[g.passed_train & (g.holdout_trades >= 8)]
        by_sess[s] = {"cells": len(g), "passed": int(g.passed_train.sum()), "passed_holdout_up": int((p.holdout_avg_r > 0).sum()),
                      "passed_with_holdout": len(p)}
    rep["by_session"] = by_sess
    if len(X):
        xs = X.groupby(["tf", "exit"]).agg(train_r=("train_total_r", "sum"), train_n=("train_trades", "sum"),
                                           holdout_r=("holdout_total_r", "sum"), holdout_n=("holdout_trades", "sum")).reset_index()
        xs["train_avg_r"] = (xs.train_r / xs.train_n.clip(lower=1)).round(3)
        xs["holdout_avg_r"] = (xs.holdout_r / xs.holdout_n.clip(lower=1)).round(3)
        rep["exits_by_tf"] = xs.to_dict("records")
    rep["spans"] = spans
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=str)

    # the models Jev reads. Single cells repeat worse than chance (see repeat_rate), so they go to Jev as
    # "unconfirmed" with their weight scaled by the measured repeat rate; entries that made money pooled over every
    # market in both TRAIN and HOLDOUT are the "proven" tier.
    live = M[M.working].sort_values("weight", ascending=False) if len(M) else M
    if len(live):                       # 0.3 / 0.6 thresholds give identical trades on binary votes: keep one
        live = live.drop_duplicates(["symbol", "tf", "session", "entry", "holdout_trades", "holdout_avg_r", "train_avg_r"])
        live = live.assign(weight=(live.weight * min(1.0, (rep["repeat_rate"] or 0) / 0.5)).round(3), tier="unconfirmed")
    pooled = (E[E.session != "all"].groupby(["tf", "entry", "setting"])
              .agg(train_r=("train_total_r", "sum"), train_n=("train_trades", "sum"),
                   holdout_r=("holdout_total_r", "sum"), holdout_n=("holdout_trades", "sum"),
                   markets=("symbol", "nunique")).reset_index())
    pooled["train_avg_r"] = (pooled.train_r / pooled.train_n.clip(lower=1)).round(3)
    pooled["holdout_avg_r"] = (pooled.holdout_r / pooled.holdout_n.clip(lower=1)).round(3)
    proven = pooled[(pooled.train_avg_r > 0) & (pooled.holdout_avg_r > 0) & (pooled.holdout_n >= 100)]
    proven = proven.drop_duplicates(["tf", "entry", "train_r", "holdout_r"])
    proven = proven.assign(weight=(proven[["train_avg_r", "holdout_avg_r"]].min(axis=1) / 0.05).clip(upper=1).round(3),
                           tier="proven").sort_values("weight", ascending=False)
    rep["proven_pooled"] = proven.to_dict("records")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=str)
    jm = {"made": stamp, "source": f"logs/edge_map/{stamp}", "train_share": TRAIN, "repeat_rate": rep["repeat_rate"],
          "note": ("proven: entry made money pooled over all markets in both the first 70% and the last 30% of history. "
                   "unconfirmed: one market / timeframe / session cell picked on the first 70% and up again on the last "
                   "30%; such cells repeat worse than chance overall, so their weights are scaled down."),
          "proven": proven.to_dict("records"),
          "models": live.to_dict("records") if len(live) else []}
    with open(os.path.join(ROOT, "logs", "jev_models.json"), "w", encoding="utf-8") as f:
        json.dump(jm, f, indent=1, default=str)

    L = [f"# Edge map {stamp}", "", f"Cells tested (market x timeframe x session x entry x setting): {rep['cells_tested']}",
         f"Passed TRAIN: {rep['passed_train']}. Of those with >= 8 HOLDOUT trades, up on HOLDOUT with the neutral exit: "
         f"{rep['passed_and_up_on_holdout_neutral']}/{rep['passed_with_holdout_trades']} (repeat rate {rep['repeat_rate']}; luck ~0.5).",
         f"Models (best exit chosen on TRAIN): {rep['models']}, working (up on HOLDOUT): {rep['working_models']}.", "",
         "## By timeframe", "", "| TF | Cells | Avg R, all cells (train) | Passed train | Up on holdout | Holdout avg R of passes |",
         "|---|---|---|---|---|---|"]
    for tf in a.tfs:
        b = by_tf.get(tf)
        if b:
            L.append(f"| {tf} | {b['cells']} | {b['avg_train_r_all_cells']:+.3f} | {b['passed']} | {b['passed_holdout_up']}/{b['passed_with_holdout']} | "
                     f"{'' if b['passed_holdout_avg_r'] is None else format(b['passed_holdout_avg_r'], '+.3f')} |")
    L += ["", "## By session", "", "| Session | Cells | Passed train | Up on holdout |", "|---|---|---|---|"]
    for s, b in by_sess.items():
        L.append(f"| {s} | {b['cells']} | {b['passed']} | {b['passed_holdout_up']}/{b['passed_with_holdout']} |")
    L += ["", "## Working models (top 40 by weight)", "",
          "| Market | TF | Session | Entry | Setting | Exit | Train n / avg R | Holdout n / avg R | Weight |", "|---|---|---|---|---|---|---|---|---|"]
    for _, m in live.head(40).iterrows():
        L.append(f"| {m.symbol} | {m.tf} | {m.session} | {m.entry} | {m.setting} | {m.exit} | {m.train_trades} / {m.train_avg_r:+.3f} | "
                 f"{m.holdout_trades} / {m.holdout_avg_r:+.3f} | {m.weight:.2f} |")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nresults: logs/edge_map/{stamp}/  models for Jev: logs/jev_models.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
