"""Cautious Giggle: isolated JEV crypto strategy research; never sends orders."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from time import monotonic
from urllib.request import Request, urlopen

MODEL = "typesafe/jev-1.13"
RESOLVED = "typesafe/jev-1.13-20260917"
STRATEGIES = ("momentum", "sweep", "breakout", "mean_reversion")
WARMUP = 200

@dataclass(frozen=True)
class Bar:
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float

@dataclass(frozen=True)
class Signal:
    strategy: str
    side: int
    stop_distance: float
    target_distance: float

@dataclass(frozen=True)
class Settings:
    equity: float = 10000.
    risk: float = .005
    max_notional: float = .35
    daily_loss: float = .02
    drawdown: float = .05
    cost_bps: float = 4.
    hold_bars: int = 24
    allow_short: bool = False

    def __post_init__(self):
        bounds = ((self.equity, 1, 1e9), (self.risk, .0001, .005),
                  (self.max_notional, .001, 1), (self.daily_loss, .001, .02),
                  (self.drawdown, .001, .05), (self.cost_bps, .01, 1000))
        if any(not math.isfinite(v) or not lo <= v <= hi for v, lo, hi in bounds):
            raise ValueError("invalid research settings")
        if type(self.hold_bars) is not int or not 1 <= self.hold_bars <= 288:
            raise ValueError("invalid hold period")

def validate(bars, interval):
    if type(interval) is not int or interval <= 0 or len(bars) < WARMUP + 2:
        raise ValueError("insufficient bars or invalid interval")
    for i, b in enumerate(bars):
        v = (b.open, b.high, b.low, b.close, b.volume)
        if (type(b.time) is not int or b.time <= 0 or
            not all(math.isfinite(x) for x in v) or min(v[:4]) <= 0 or b.volume < 0 or
            b.low > min(b.open, b.close) or b.high < max(b.open, b.close) or
            (i and b.time - bars[i-1].time != interval)):
            raise ValueError("invalid, missing, duplicate or unordered bar at row %d" % i)

def load_csv(path):
    result = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            ts = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
            if ts.tzinfo is None:
                raise ValueError("timestamps must include timezone")
            t = ts.timestamp()
            if t != int(t):
                raise ValueError("timestamps must use integer seconds")
            result.append(Bar(int(t), *(float(row[k]) for k in ("open","high","low","close","volume"))))
    return result

def ema(values, n):
    value = values[0]
    alpha = 2 / (n+1)
    for x in values[1:]:
        value += alpha * (x-value)
    return value

def features(bars):
    """Closed bars only; trailing fixed-size window. No backward filling."""
    w = bars[-WARMUP:]
    if len(w) != WARMUP:
        return None
    c = w[-1].close
    closes = [b.close for b in w]
    tr, up, down = [], [], []
    for a,b in zip(w,w[1:]):
        tr.append(max(b.high-b.low, abs(b.high-a.close), abs(b.low-a.close)))
        u,d = b.high-a.high,a.low-b.low
        up.append(u if u > max(0,d) else 0.)
        down.append(d if d > max(0,u) else 0.)
    atr = mean(tr[-14:])
    if atr <= 0 or sum(b.volume for b in w[-20:]) <= 0:
        return None
    dx = []
    for i in range(len(tr)-13, len(tr)+1):
        p,m = sum(up[i-14:i]),sum(down[i-14:i])
        dx.append(100*abs(p-m)/(p+m) if p+m else 0.)
    adx = mean(dx)  # simple rolling DX; not Wilder-smoothed ADX
    fast,mid,slow = (ema(closes,n) for n in (20,50,200))
    prior = w[-21:-1]
    hi,lo = max(b.high for b in prior),min(b.low for b in prior)
    prev_vol = mean(b.volume for b in prior)
    recent = w[-20:]
    volsum = sum(b.volume for b in recent)
    vwap = sum((b.high+b.low+b.close)/3*b.volume for b in recent)/volsum
    sigma = pstdev(closes[-20:])
    widths = [4*pstdev(closes[j-20:j])/mean(closes[j-20:j]) for j in range(140,200)]
    compression = widths[-1] <= sorted(widths[:-1])[len(widths[:-1])//4]
    return dict(price=c, atr=atr, adx=adx, fast=fast, mid=mid, slow=slow,
                high=hi, low=lo, relative_volume=w[-1].volume/prev_vol if prev_vol else 0.,
                vwap=vwap, z=(c-vwap)/sigma if sigma else 0., compression=compression,
                candle_high=w[-1].high,candle_low=w[-1].low,previous_close=w[-2].close)

def candidates(f, cfg):
    if not f:
        return []
    c,a=f["price"],f["atr"]
    if not .0001 <= a/c <= .05 or f["relative_volume"] < .5:
        return []
    out=[]
    def add(name, side, target=None):
        if side < 0 and not cfg.allow_short:
            return
        stop = 2*a
        reward = 2.5*stop if target is None else target
        cost = 2*cfg.cost_bps/10000*c
        if reward-cost >= 1.5*(stop+cost):
            out.append(Signal(name,side,stop,reward))
    if f["compression"] and f["relative_volume"] >= 1.5:
        if c > f["high"]: add("breakout",1)
        if c < f["low"]: add("breakout",-1)
    if f["relative_volume"] >= 1.2:
        if f["candle_low"] < f["low"] and c > f["low"]: add("sweep",1)
        if f["candle_high"] > f["high"] and c < f["high"]: add("sweep",-1)
    if f["adx"] >= 22:
        if f["fast"] > f["mid"] > f["slow"] and f["previous_close"] <= f["fast"] < c:
            add("momentum",1)
        if f["fast"] < f["mid"] < f["slow"] and f["previous_close"] >= f["fast"] > c:
            add("momentum",-1)
    if f["adx"] <= 18:
        if f["z"] <= -2: add("mean_reversion",1,f["vwap"]-c)
        if f["z"] >= 2: add("mean_reversion",-1,c-f["vwap"])
    # Contradictory directions are not a tradable consensus.
    return out if len({s.side for s in out}) <= 1 else []

def select_rules(options):
    return options[0] if options else None

class Jev:
    """Explicit, bounded external inference. Only numeric aggregate features leave the host."""
    def __init__(self, key, max_calls, transport=None, deadline=1.):
        if not key or type(max_calls) is not int or not 1 <= max_calls <= 400:
            raise ValueError("JEV requires key and explicit bounded call budget")
        if not math.isfinite(deadline) or not 0 < deadline <= 5:
            raise ValueError("invalid deadline")
        self.key,self.max_calls,self.deadline=key,max_calls,deadline
        self.transport=transport or self.post
        self.audit=[]
    def post(self,payload):
        req=Request("https://openrouter.ai/api/alpha/decisions",json.dumps(payload,allow_nan=False).encode(),
                    {"Authorization":"Bearer "+self.key,"Content-Type":"application/json"})
        with urlopen(req,timeout=self.deadline) as res:
            return json.loads(res.read(200000))
    def choose(self,f,options):
        if not options or len(self.audit)>=self.max_calls:
            return None
        choices={s.strategy:s for s in options}
        criteria={"hold":"No sufficiently credible net edge; stay flat"}
        criteria.update({n:"Select this pre-screened "+n+" candidate only if credible after costs" for n in choices})
        state={"features":f,"candidates":[asdict(s) for s in options]}
        payload={"model":MODEL,"state":state,"questions":{"direction":{"type":"choice",
            "instructions":{"question":"Historical crypto closed-bar research only. Select one candidate or hold. Scores are not calibrated return probabilities."},
            "criteria":criteria}}}
        start=monotonic()
        audit={"status":"error","choice":"hold"}
        try:
            response=self.transport(payload)
            audit["latency_ms"]=1000*(monotonic()-start)
            if audit["latency_ms"]>1000*self.deadline:
                raise ValueError("late response")
            if response.get("model") not in (MODEL,RESOLVED):
                raise ValueError("unexpected model")
            action=response["answers"]["direction"]["choice"]
            if action not in criteria:
                raise ValueError("unexpected choice")
            audit.update(status="ok",choice=action,provider_id=response["model"])
            return choices.get(action)
        except Exception as exc:
            audit["error_type"]=type(exc).__name__
            return None
        finally:
            audit.setdefault("latency_ms",1000*(monotonic()-start))
            self.audit.append(audit)

def size(equity,price,stop,cfg):
    cost=cfg.cost_bps/10000
    if not all(math.isfinite(x) and x>0 for x in (equity,price,stop)):
        return 0.
    return min(equity*cfg.risk/(stop+cost*(2*price+stop)),equity*cfg.max_notional/price)

def replay(bars, interval, cfg, start, chooser=select_rules, jev=None, only=None):
    """One symbol, one position, next open fills, conservative same-bar stop priority.
    Costs are a configurable per-side all-in approximation; funding/swaps not modeled.
    """
    validate(bars,interval)
    if not WARMUP <= start < len(bars)-1:
        raise ValueError("invalid holdout boundary")
    cash=peak=day_start=cfg.equity
    dd=0.; stopped=False; daily_halt=False; day=None
    pos=None; pending=None; trades=[]; curve=[]; counts={}
    k=cfg.cost_bps/10000
    def marked(price):
        return cash+(pos["side"]*pos["qty"]*(price-pos["entry"])-pos["qty"]*price*k if pos else 0.)
    def close(price,reason,t):
        nonlocal cash,pos
        p=pos
        pnl=p["side"]*p["qty"]*(price-p["entry"])-p["qty"]*k*(p["entry"]+price)
        cash+=pnl+p["entry"]*p["qty"]*k
        trades.append(dict(strategy=p["strategy"],side=p["side"],entry=p["entry"],exit=price,
                           entry_time=p["time"],exit_time=t,reason=reason,pnl=pnl))
        pos=None
    for i in range(start,len(bars)):
        b=bars[i]
        d=b.time//86400
        if d!=day:
            day=d; day_start=marked(b.open); daily_halt=False
        # Mark existing positions at the next open before allocating fresh risk.
        eq=marked(b.open)
        peak=max(peak,eq)
        dd=max(dd,(peak-eq)/peak)
        stopped=stopped or dd>=cfg.drawdown
        daily_halt=daily_halt or eq<=day_start*(1-cfg.daily_loss)
        if pos and (stopped or daily_halt):
            close(b.open,"risk_halt",b.time)
        if pending and not pos and not stopped and not daily_halt:
            s=pending
            qty=size(cash,b.open,s.stop_distance,cfg)
            if qty>0 and s.stop_distance < b.open and s.target_distance < b.open:
                cash-=qty*b.open*k
                pos=dict(strategy=s.strategy,side=s.side,qty=qty,entry=b.open,time=b.time,i=i,
                         stop=b.open-s.side*s.stop_distance,target=b.open+s.side*s.target_distance)
        pending=None
        if pos:
            p=pos
            if p["side"]==1:
                stop_hit=b.low<=p["stop"]; target_hit=b.high>=p["target"]
                stop_price=min(b.open,p["stop"])
            else:
                stop_hit=b.high>=p["stop"]; target_hit=b.low<=p["target"]
                stop_price=max(b.open,p["stop"])
            if stop_hit: close(stop_price,"stop",b.time)
            elif target_hit: close(p["target"],"target",b.time)
            elif i-p["i"]+1>=cfg.hold_bars: close(b.close,"time",b.time)
        eq=marked(b.close)
        peak=max(peak,eq); dd=max(dd,(peak-eq)/peak)
        stopped=stopped or dd>=cfg.drawdown
        daily_halt=daily_halt or eq<=day_start*(1-cfg.daily_loss)
        if pos and (stopped or daily_halt or i==len(bars)-1):
            close(b.close,"risk_halt" if stopped or daily_halt else "end",b.time)
            eq=cash
        curve.append(eq)
        if not pos and not stopped and not daily_halt and i<len(bars)-1:
            f=features(bars[i-WARMUP+1:i+1])
            options=candidates(f,cfg)
            if only: options=[s for s in options if s.strategy==only]
            if options:
                counts["candidates"]=counts.get("candidates",0)+1
                pending=jev.choose(f,options) if jev else chooser(options)
                if pending not in options: pending=None
                if pending: counts[pending.strategy]=counts.get(pending.strategy,0)+1
    wins=sum(t["pnl"] for t in trades if t["pnl"]>0)
    losses=-sum(t["pnl"] for t in trades if t["pnl"]<0)
    return dict(initial_equity=cfg.equity,final_equity=cash,net_pnl=cash-cfg.equity,
                trade_count=len(trades),profit_factor=wins/losses if losses else None,
                max_close_open_drawdown=dd,halted=stopped,counts=counts,trades=trades,
                equity_curve=curve,model_audit=jev.audit if jev else [])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--interval",type=int,default=300)
    p.add_argument("--cost-bps",type=float,required=True)
    p.add_argument("--allow-short",action="store_true")
    p.add_argument("--allow-external-jev",action="store_true")
    p.add_argument("--max-calls",type=int,default=0)
    a=p.parse_args()
    if a.out.exists(): p.error("output exists")
    if bool(a.max_calls)!=a.allow_external_jev: p.error("explicit external inference and call budget required together")
    bars=load_csv(a.csv); validate(bars,a.interval)
    cfg=Settings(cost_bps=a.cost_bps,allow_short=a.allow_short)
    start=max(WARMUP,int(.6*len(bars)))
    result={"mode":"research_only","promotion_eligible":False,"model":MODEL,
            "settings":asdict(cfg),"holdout_start":bars[start].time,
            "limitations":["single symbol","OHLCV bar execution approximation","no funding, swap, order book or true liquidity",
                           "rolling VWAP is a bar-volume proxy; tick volume is not traded volume",
                           "no calibrated model probabilities or live execution","fixed 60/40 split; not a full walk-forward"],
            "rules":replay(bars,a.interval,cfg,start),
            "individual":{s:replay(bars,a.interval,cfg,start,only=s) for s in STRATEGIES},
            "flat":{"net_pnl":0,"trade_count":0}}
    if a.allow_external_jev:
        jev=Jev(os.environ.get("OPENROUTER_API_KEY"),a.max_calls)
        result["jev"]=replay(bars,a.interval,cfg,start,jev=jev)
    with a.out.open("x") as fh:
        json.dump(result,fh,allow_nan=False)
    print(json.dumps({k:{x:v[x] for x in ("net_pnl","trade_count","profit_factor","max_close_open_drawdown")}
                      for k,v in result.items() if k in ("rules","jev")}))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
