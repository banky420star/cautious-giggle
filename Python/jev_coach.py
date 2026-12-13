"""Gemma coaches Jev: she reviews Jev's closed trades, names his mistakes and changes what he works with.

User 2026-11-29: Jev leads and makes the decisions; Gemma's job is to fix his mistakes and change things so he
decides better. Every `every_min` (and only when Jev has closed new trades) Gemma reads Jev's recent trades: market,
side, the option and stop he picked, his probabilities, the desk he saw, and how each trade ended. She answers with:

  * mistakes   what went wrong, trade by trade, in plain words
  * lessons    up to 6 short rules Jev reads before every decision (state["coach"])
  * markets    a note per market ("stop out of trend on silver: wait for the H1 vote to agree")
  * settings   bounded changes the code applies to Jev, never anything else:
                 min_confidence  clamped to [conf_min, conf_max] (default 0.50 .. 0.75)
                 sit_out         markets Jev stops trading; only markets where Jev has >= `sit_out_min_trades`
                                 closed trades and a net loss, at most `sit_out_max` of them, reviewed every round

Result: logs/jev_coach.json (Jev reads it, Python/gemma_trader.JevTrader.refresh_coach), history in
logs/jev_coach.jsonl. Config: trading.jev_trader.coach. Gemma runs locally (Ollama), on her own thread.
"""
from __future__ import annotations

import json
import os
import threading
import time

DEFAULTS = {"enabled": True, "every_min": 60, "model": "gemma4:e4b-it-qat", "url": "http://127.0.0.1:11434",
            "timeout_s": 240, "last_trades": 20, "conf_min": 0.50, "conf_max": 0.75,
            "sit_out_min_trades": 3, "sit_out_max": 3}

SCHEMA = {"type": "object",
          "properties": {"mistakes": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                         "lessons": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                         "markets": {"type": "object", "additionalProperties": {"type": "string"}},
                         "min_confidence": {"type": "number"},
                         "sit_out": {"type": "array", "items": {"type": "string"}}},
          "required": ["mistakes", "lessons", "markets", "min_confidence", "sit_out"]}

PROMPT = """You coach Jev, the lead trader of a small trading desk. Jev picks buy / sell (each with a tight, normal or
wide stop) or hold, and trades when his probability for a side is at least his confidence floor (now {conf:.2f}).
Each trade risks {risk}% of the account. Review his recent closed trades below, oldest first, and help him do better.

{trades}

Summary by market: {by_market}

Your job:
1. mistakes: for up to 8 of the losing trades, say what he got wrong in one short sentence each (wrong side against the trend, stop too
   tight for the wiggle, traded on weak evidence, piled into the same bet, etc.), pointing at what he read when he
   traded where it is given. Use only what the data shows; never just say "it lost".
2. lessons: up to 6 short, concrete rules Jev should follow from now on. Keep the ones that still hold, drop the rest.
   Current lessons: {lessons}
3. markets: a short note for each market where his trading should change (key = market name as written above).
4. min_confidence: his new confidence floor between {lo:.2f} and {hi:.2f}. Raise it when he loses on marginal calls,
   lower it only when his high-confidence trades are clearly winning and he is missing good ones.
5. sit_out: markets he should stop trading for now. Only markets with at least {min_n} closed trades and a net loss
   can be listed: {eligible}. List none if he should keep trading them.
"""


def _read_jsonl(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                try:
                    yield json.loads(ln)
                except ValueError:
                    continue
    except OSError:
        return


class JevCoach:
    def __init__(self, cfg: dict | None, jev, logger=None, ask=None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.enabled = bool(self.cfg.get("enabled"))
        self.jev = jev
        self.log = logger
        self._ask = ask
        d = os.path.dirname(jev.events)
        self.path = os.path.join(d, str(jev.cfg.get("coach_file") or "jev_coach.json"))
        self.history = self.path[:-5] + ".jsonl" if self.path.endswith(".json") else self.path + ".log"
        self.trade_log = os.path.join(d, "trade_events.jsonl")
        self._last = 0.0
        self._busy = threading.Lock()

    # ------------------------------------------------------------------ Jev's record
    def closed_trades(self) -> list[dict]:
        """Jev's closed trades, oldest first: what he opened (option, stops, probabilities) and the profit."""
        opens, closed = {}, []
        for e in _read_jsonl(self.jev.events):
            if e.get("event") == "open" and e.get("ticket"):
                opens[str(e["ticket"])] = e
            elif e.get("event") == "closed" and str(e.get("ticket")) in opens:
                closed.append((str(e["ticket"]), e))
        profit: dict = {}
        seen = set()
        for e in _read_jsonl(self.trade_log):
            if e.get("event") != "trade_closed":
                continue
            p = e.get("payload") or {}
            t = str(p.get("ticket"))
            if t in opens and p.get("deal_id") not in seen:
                seen.add(p.get("deal_id"))
                profit[t] = profit.get(t, 0.0) + float(p.get("profit") or 0.0)
        out = []
        for t, c in closed:
            o = opens[t]
            pr = profit.get(t, c.get("profit"))
            if pr is None:
                continue
            out.append({"ticket": t, "symbol": o.get("symbol"), "side": o.get("side"), "opened": o.get("t"),
                        "held_min": round((float(c.get("t", 0)) - float(o.get("t", 0))) / 60),
                        "option": o.get("option", "normal"), "confidence": o.get("confidence"), "why": o.get("why"),
                        "risk_pct": o.get("risk_pct"), "exit": c.get("reason"), "profit": round(float(pr), 2),
                        "saw": o.get("saw")})
        return out

    # ------------------------------------------------------------------ one review
    def review(self, now: float | None = None) -> dict | None:
        now = time.time() if now is None else now
        trades = self.closed_trades()[-int(self.cfg["last_trades"]):]
        if not trades:
            return None
        prev = self.load()
        if prev.get("last_ticket") == trades[-1]["ticket"]:
            return None                                   # nothing new to learn from
        by: dict = {}
        for t in trades:
            b = by.setdefault(t["symbol"], {"n": 0, "won": 0, "net": 0.0})
            b["n"] += 1
            b["won"] += t["profit"] > 0
            b["net"] += t["profit"]
        lo, hi = float(self.cfg["conf_min"]), float(self.cfg["conf_max"])
        eligible = sorted(s for s, b in by.items() if b["n"] >= int(self.cfg["sit_out_min_trades"]) and b["net"] < 0)
        lines = [f"- {t['symbol']} {t['side']} ({t['option']} stop), confidence {t['confidence']}, {t['why']}; "
                 f"held {t['held_min']} min, {t['exit']}, profit ${t['profit']:+.2f}"
                 + (f"\n  What he read when he traded: {' '.join(str(t['saw']).split())}" if t.get("saw") else "")
                 for t in trades]
        prompt = PROMPT.format(conf=float(self.jev.cfg["min_confidence"]), risk=self.jev.cfg["risk_pct"],
                               trades="\n".join(lines),
                               by_market="; ".join(f"{s}: {b['won']}/{b['n']} won, net ${b['net']:+.2f}" for s, b in by.items()),
                               lessons="; ".join(prev.get("lessons") or []) or "none yet",
                               lo=lo, hi=hi, min_n=int(self.cfg["sit_out_min_trades"]), eligible=", ".join(eligible) or "none")
        if self._ask:
            js = self._ask(prompt)
        else:
            from Python.external_voters import ollama_json
            js = ollama_json(self.cfg["url"], self.cfg["model"], prompt, SCHEMA, num_predict=2000,
                             timeout=int(self.cfg["timeout_s"]))
        # bound what Gemma may change
        conf = min(hi, max(lo, float(js.get("min_confidence", self.jev.cfg["min_confidence"]) or lo)))
        sit = [s for s in (js.get("sit_out") or []) if s in eligible][: int(self.cfg["sit_out_max"])]
        out = {"t": now, "by": self.cfg["model"], "trades_reviewed": len(trades), "last_ticket": trades[-1]["ticket"],
               "mistakes": [str(x)[:300] for x in (js.get("mistakes") or [])][:12],
               "lessons": [str(x)[:200] for x in (js.get("lessons") or [])][:6],
               "markets": {str(k): str(v)[:240] for k, v in (js.get("markets") or {}).items() if k in by},
               "settings": {"min_confidence": round(conf, 2), "sit_out": sit},
               "record": {s: {**b, "net": round(b["net"], 2)} for s, b in by.items()}}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, self.path)
        with open(self.history, "a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
        if self.log:
            self.log.info(f"Gemma coached Jev on {len(trades)} trades: floor {conf:.2f}, sit out {sit or 'none'}; "
                          + " | ".join(out["lessons"][:3]))
        return out

    def load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                return json.load(f) or {}
        except (OSError, ValueError):
            return {}

    def tick(self, now: float | None = None) -> None:
        """Main loop: start a review in the background when one is due (never blocks the bot)."""
        now = time.time() if now is None else now
        if not self.enabled or now - self._last < float(self.cfg["every_min"]) * 60 or self._busy.locked():
            return
        self._last = now

        def run():
            with self._busy:
                try:
                    self.review()
                except Exception as exc:
                    if self.log:
                        self.log.warning(f"Jev coach (Gemma) failed: {type(exc).__name__}: {exc}")
        threading.Thread(target=run, name="jev-coach", daemon=True).start()
