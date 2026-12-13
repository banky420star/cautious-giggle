"""TradingView community strategies, re-implemented from their published rules as council voters.

Shortlist and rules: CompetitionHQ/research_notes/TradingView strategies/tradingview_strategies.md (2026-11-27).
Every voter is written from the rule description in our own words (no Pine code copied: LuxAlgo scripts are
CC BY-NC-SA) and is causal: the vote on a bar uses only that bar and earlier ones, on real OHLC (never
Heikin-Ashi). Votes run -1 (sell) .. +1 (buy), 0 = no view, the same contract as Python/indicator_council.

    squeeze       Squeeze Momentum [LazyBear]      volatility release, follows the momentum sign while it grows
    ut_bot        UT Bot Alerts [QuantNomad]       ATR(10) x 2 ratcheting trailing stop, side of the stop
    wavetrend     WaveTrend Oscillator [LazyBear]  fade: wt1 crossing wt2 beyond +-53, view held 6 bars
    chandelier    Chandelier Exit [everget]        22-bar extreme -/+ 3 ATR(22) trailing stop, side of the stop
    hull          Hull Suite [InSilico]            HMA(55) slope against its value 2 bars ago
    range_filter  Range Filter [DonovanWall]       smoothed-range filter; votes only when it is moving (chop = 0)
    vix_fix       CM Williams Vix Fix [ChrisMoody] long-only capitulation: WVF above its band or 85th pct

Switched on with trading.tradingview_voters.enabled (Server_AGI calls indicator_council.use_tradingview).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRATEGIES = {
    "squeeze": "TV Squeeze Momentum release",
    "ut_bot": "TV UT Bot ATR trail",
    "wavetrend": "TV WaveTrend fade",
    "chandelier": "TV Chandelier Exit trail",
    "hull": "TV Hull Suite slope",
    "range_filter": "TV Range Filter trend",
    "vix_fix": "TV Williams Vix Fix bottoms",
}


def _ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def _tr(df: pd.DataFrame) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    return pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    return _tr(df).ewm(alpha=1 / n, adjust=False).mean()


def _rolling_dot(x: pd.Series, w: np.ndarray) -> pd.Series:
    """sum(w[k] * x[t-n+1+k]) over each trailing window of len(w); NaN until the window is full of numbers."""
    a = x.to_numpy(dtype=float)
    n = len(w)
    out = np.full(len(a), np.nan)
    if len(a) >= n:
        full = np.convolve(np.nan_to_num(a), w[::-1], mode="valid")
        bad = np.convolve(np.isnan(a).astype(float), np.ones(n), mode="valid") > 0
        full[bad] = np.nan
        out[n - 1:] = full
    return pd.Series(out, index=x.index)


def _wma(x: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return _rolling_dot(x, w / w.sum())


def _linreg_end(x: pd.Series, n: int) -> pd.Series:
    """Value of the least-squares line through the last n points, at the last point (Pine linreg(x, n, 0)).
    That value is linear in the window, so it is one fixed weight vector."""
    t = np.arange(n, dtype=float)
    tm, tv = t.mean(), ((t - t.mean()) ** 2).sum()
    return _rolling_dot(x, 1.0 / n + (t - tm) * (n - 1 - tm) / tv)


# --------------------------------------------------------------------------- the indicators
def squeeze_parts(df: pd.DataFrame, n: int = 20, bb_mult: float = 2.0, kc_mult: float = 1.5):
    c, h, l = df["close"].astype(float), df["high"].astype(float), df["low"].astype(float)
    basis, sd = c.rolling(n).mean(), c.rolling(n).std(ddof=0)
    rng = _tr(df).rolling(n).mean()
    sqz_on = ((basis - bb_mult * sd) > (basis - kc_mult * rng)) & ((basis + bb_mult * sd) < (basis + kc_mult * rng))
    mid = ((h.rolling(n).max() + l.rolling(n).min()) / 2 + basis) / 2
    mom = _linreg_end(c - mid, n)
    return sqz_on, mom


def atr_trail(c: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """UT Bot's ratcheting stop: follows price by `loss`, only tightens while price stays on one side."""
    stop = np.full(len(c), np.nan)
    for i in range(len(c)):
        if not np.isfinite(loss[i]):
            continue
        p = stop[i - 1] if i and np.isfinite(stop[i - 1]) else c[i] - loss[i]
        if c[i] > p and c[i - 1] > p:
            stop[i] = max(p, c[i] - loss[i])
        elif c[i] < p and c[i - 1] < p:
            stop[i] = min(p, c[i] + loss[i])
        else:
            stop[i] = c[i] - loss[i] if c[i] > p else c[i] + loss[i]
    return stop


def chandelier_parts(df: pd.DataFrame, n: int = 22, mult: float = 3.0):
    c = df["close"].astype(float).to_numpy()
    a = (_atr(df, n) * mult).to_numpy()
    hi = df["close"].astype(float).rolling(n).max().to_numpy()   # "use close for extremums" (script default)
    lo = df["close"].astype(float).rolling(n).min().to_numpy()
    ls, ss = hi - a, lo + a
    dirn = np.zeros(len(c))
    d = 1.0
    for i in range(1, len(c)):
        if not (np.isfinite(ls[i]) and np.isfinite(ss[i])):
            continue
        if np.isfinite(ls[i - 1]) and c[i - 1] > ls[i - 1]:
            ls[i] = max(ls[i], ls[i - 1])
        if np.isfinite(ss[i - 1]) and c[i - 1] < ss[i - 1]:
            ss[i] = min(ss[i], ss[i - 1])
        if np.isfinite(ss[i - 1]) and c[i] > ss[i - 1]:
            d = 1.0
        elif np.isfinite(ls[i - 1]) and c[i] < ls[i - 1]:
            d = -1.0
        dirn[i] = d
    return dirn, ls, ss, a


def wavetrend_parts(df: pd.DataFrame, n1: int = 10, n2: int = 21):
    ap = (df["high"] + df["low"] + df["close"]).astype(float) / 3
    esa = _ema(ap, n1)
    d = _ema((ap - esa).abs(), n1)
    ci = (ap - esa) / (0.015 * d.replace(0, np.nan))
    wt1 = _ema(ci.fillna(0), n2)
    return wt1, wt1.rolling(4).mean()


def hma(x: pd.Series, n: int = 55) -> pd.Series:
    return _wma(2 * _wma(x, n // 2) - _wma(x, n), int(np.sqrt(n)))


def range_filter_parts(df: pd.DataFrame, per: int = 100, mult: float = 3.0):
    c = df["close"].astype(float)
    smrng = (_ema(_ema(c.diff().abs(), per), per * 2 - 1) * mult).to_numpy()
    cc = c.to_numpy()
    filt = np.full(len(cc), np.nan)
    for i in range(len(cc)):
        if not np.isfinite(smrng[i]):
            continue
        p = filt[i - 1] if i and np.isfinite(filt[i - 1]) else cc[i]
        r = smrng[i]
        filt[i] = max(p, cc[i] - r) if cc[i] > p else min(p, cc[i] + r) if cc[i] < p else p
    f = pd.Series(filt, index=c.index)
    up = (f > f.shift()).astype(int)
    dn = (f < f.shift()).astype(int)
    # Pine keeps counting the last direction while the filter is flat; a flat filter is our "chop" signal
    upward = up.groupby((up != up.shift()).cumsum()).cumsum() * up
    downward = dn.groupby((dn != dn.shift()).cumsum()).cumsum() * dn
    return f, upward, downward, pd.Series(smrng, index=c.index)


def vix_fix_parts(df: pd.DataFrame, n: int = 22, bbl: int = 20, mult: float = 2.0, lb: int = 50, ph: float = 0.85):
    c, l = df["close"].astype(float), df["low"].astype(float)
    hc = c.rolling(n).max()
    wvf = (hc - l) / hc * 100
    upper = wvf.rolling(bbl).mean() + mult * wvf.rolling(bbl).std(ddof=0)
    range_high = wvf.rolling(lb).max() * ph
    return wvf, upper, range_high


# --------------------------------------------------------------------------- votes
def votes(df: pd.DataFrame) -> pd.DataFrame:
    """Vote per TradingView strategy per bar (columns = STRATEGIES keys). Same contract as indicator_council.votes."""
    c = df["close"].astype(float)
    out = pd.DataFrame(index=df.index)
    atr14 = _atr(df, 14)

    sqz_on, mom = squeeze_parts(df)
    growing = (mom.abs() > mom.shift().abs()) & (np.sign(mom) == np.sign(mom.shift()))
    out["squeeze"] = np.where(~sqz_on & growing, np.clip(mom / atr14.replace(0, np.nan), -1, 1), 0.0)

    loss = (2.0 * _atr(df, 10)).to_numpy()
    stop = atr_trail(c.to_numpy(), loss)
    out["ut_bot"] = np.clip((c.to_numpy() - stop) / loss, -1, 1)

    wt1, wt2 = wavetrend_parts(df)
    cross_up = (wt1 > wt2) & (wt1.shift() <= wt2.shift()) & (wt1 < -53)
    cross_dn = (wt1 < wt2) & (wt1.shift() >= wt2.shift()) & (wt1 > 53)
    ev = pd.Series(np.where(cross_up, 1.0, np.where(cross_dn, -1.0, np.nan)), index=df.index)
    out["wavetrend"] = ev.ffill(limit=6).fillna(0.0)

    dirn, ls, ss, a = chandelier_parts(df)
    trail = np.where(dirn > 0, ls, ss)
    out["chandelier"] = np.where(dirn != 0, np.clip((c.to_numpy() - trail) / a, -1, 1), 0.0)

    hm = hma(c, 55)
    out["hull"] = np.clip((hm - hm.shift(2)) / (0.25 * atr14.replace(0, np.nan)), -1, 1)

    f, upward, downward, _ = range_filter_parts(df)
    out["range_filter"] = np.where((upward > 0) & (c > f), 1.0, np.where((downward > 0) & (c < f), -1.0, 0.0))

    wvf, upper, rh = vix_fix_parts(df)
    spike = pd.Series(np.where((wvf >= upper) | (wvf >= rh), 1.0, np.nan), index=df.index)
    out["vix_fix"] = spike.ffill(limit=6).fillna(0.0)

    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)


# --------------------------------------------------------------------------- why each one votes (war room)
def readings(df: pd.DataFrame, r) -> dict:
    """Last-bar reading per voter, built with indicator_council._r so the war room shows them like the others."""
    if len(df) < 60:
        return {}
    c = df["close"].astype(float)
    px = float(c.iloc[-1])
    a14 = float(_atr(df, 14).iloc[-1]) or 1e-9
    v = votes(df).iloc[-1]
    out = {}

    sqz_on, mom = squeeze_parts(df)
    m = float(mom.iloc[-1]) / a14 if np.isfinite(mom.iloc[-1]) else 0.0
    on = bool(sqz_on.iloc[-1])
    out["squeeze"] = r(m, -2, 2, [0, 2], [-2, 0], ("SQZ on" if on else f"mom {m:+.2f}"),
                       ("Bollinger Bands are inside the Keltner Channel: volatility is squeezed, so no vote until it releases."
                        if on else f"Squeeze is off; momentum is {m:+.2f} ATR and "
                        + ("still growing, so it follows it." if v["squeeze"] else "fading, so no vote.")))
    loss = (2.0 * _atr(df, 10)).to_numpy()
    stop = float(atr_trail(c.to_numpy(), loss)[-1])
    g = (px - stop) / float(loss[-1] or 1e-9)
    out["ut_bot"] = r(g, -2, 2, [0, 2], [-2, 0], f"{'above' if g >= 0 else 'below'} trail",
                      f"Price {px:.5g} is {'above' if g >= 0 else 'below'} the UT Bot trailing stop at {stop:.5g} "
                      f"({abs(g):.2f} x the 2-ATR step), so it says {'buy' if g >= 0 else 'sell'}.")
    wt1, wt2 = wavetrend_parts(df)
    w1, w2 = float(wt1.iloc[-1]), float(wt2.iloc[-1])
    out["wavetrend"] = r(w1, -100, 100, [-100, -53], [53, 100], f"WT {w1:+.0f}",
                         f"WaveTrend {w1:+.0f} vs its signal {w2:+.0f}: " +
                         ("a recent turn up from oversold, so it bets on a bounce." if v["wavetrend"] > 0 else
                          "a recent turn down from overbought, so it bets on a pullback." if v["wavetrend"] < 0 else
                          "no turn beyond ±53 in the last 6 bars, so no vote."), 0)
    dirn, ls, ss, a = chandelier_parts(df)
    tr = ls[-1] if dirn[-1] > 0 else ss[-1]
    g = (px - tr) / float(a[-1] or 1e-9)
    out["chandelier"] = r(g, -2, 2, [0, 2], [-2, 0], f"{'LONG' if dirn[-1] > 0 else 'SHORT'} exit",
                          f"Chandelier says {'long' if dirn[-1] > 0 else 'short'}: price is {abs(g):.2f} x 3 ATR(22) "
                          f"{'above' if g >= 0 else 'below'} the exit at {tr:.5g}.")
    hm = hma(c, 55)
    s = float((hm.iloc[-1] - hm.iloc[-3]) / a14) if len(hm) > 3 else 0.0
    out["hull"] = r(s, -1, 1, [0, 1], [-1, 0], f"slope {s:+.2f}",
                    f"Hull MA(55) moved {s:+.2f} ATR over 2 bars: trend {'up' if s >= 0 else 'down'} (full vote at ±0.25 ATR).")
    f, upward, downward, smr = range_filter_parts(df)
    fv = float(f.iloc[-1])
    out["range_filter"] = r(float(v["range_filter"]), -1, 1, [0.5, 1], [-1, -0.5],
                            "rising" if upward.iloc[-1] else "falling" if downward.iloc[-1] else "flat",
                            f"Range filter at {fv:.5g} is " + ("rising with price above it: uptrend." if v["range_filter"] > 0 else
                                                               "falling with price below it: downtrend." if v["range_filter"] < 0 else
                                                               "flat or price on the wrong side: chop, so no vote."), 0)
    wvf, upper, rh = vix_fix_parts(df)
    x = float(wvf.iloc[-1])
    out["vix_fix"] = r(x, 0, max(5.0, float(upper.iloc[-1]) * 1.5), [float(min(upper.iloc[-1], rh.iloc[-1])), 99], [],
                       f"WVF {x:.2f}", "Williams Vix Fix " + (f"{x:.2f} spiked past its band in the last 6 bars: a panic low, "
                                                              "so it bets long." if v["vix_fix"] else
                                                              f"{x:.2f} is calm (band {float(upper.iloc[-1]):.2f}): no vote; it only ever votes buy."))
    return out
