"""Once-a-day jobs the running bot starts itself.

The market scout (tools/market_scout.py) was a launchd job, but macOS will not let a background launchd job open
files on the external AI_DRIVE: it never started ("spawn failed", exit 78; 2026-11-24). The bot runs from Terminal,
which can reach the drive, so it starts the scout in its own process once a day at 07:15 UTC. The scout keeps its
own "already ran today" check (logs/market_scout.json), and when it adds a market it stops the bot, which the
supervisor loop (scripts/mac/start_bot.sh) starts again with the new list.

The end-of-day P&L report (tools/daily_pnl.py) was a launchd job too, at 00:05 local time for the day that just
ended. Its last run was 2026-11-25. The bot now starts it the same way, at 00:05 local time; the report itself
skips a day it has already sent.
"""
from __future__ import annotations

DAILY_PNL_AT_LOCAL = (0, 5)


def daily_pnl_due(now: float, started_on: str | None, at=DAILY_PNL_AT_LOCAL) -> bool:
    """True once it is past `at` (the Mac's local time) today and the bot has not started a report today."""
    t = dt.datetime.fromtimestamp(now).astimezone()
    return (t.hour, t.minute) >= tuple(at) and started_on != t.strftime("%Y-%m-%d")


def maybe_start_daily_pnl(root: str, now: float, logger=None):
    """Start tools/daily_pnl.py (yesterday's report) in the background if it is due. Returns the process or None."""
    tmp = os.path.join(root, ".tmp")
    try:
        with open(os.path.join(tmp, "daily_pnl_started"), encoding="utf-8") as f:
            started = f.read().strip()
    except OSError:
        started = None
    if not daily_pnl_due(now, started):
        return None
    os.makedirs(tmp, exist_ok=True)
    with open(os.path.join(tmp, "daily_pnl_started"), "w", encoding="utf-8") as f:
        f.write(dt.datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d"))
    proc = _spawn(root, "daily_pnl.py", "daily_pnl.log", "bot: daily P&L report")
    if logger:
        logger.info(f"DAILY P&L REPORT started (pid {proc.pid}): yesterday's result to Telegram, log logs/daily_pnl.log")
    return proc


def _spawn(root: str, script: str, log_name: str, headline: str):
    """Run one tool from the project in its own session, with the bot's account settings, output to logs/`log_name`."""
    log = open(os.path.join(root, "logs", log_name), "a", encoding="utf-8")
    log.write(f"{dt.datetime.now():%F %T} {headline}\n")
    log.flush()
    return subprocess.Popen([sys.executable, os.path.join("tools", script)], cwd=root, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "PYTHONPATH": root, "PYTHONUNBUFFERED": "1"})

import datetime as dt
import json
import os
import subprocess
import sys

SCOUT_AT_UTC = (7, 15)


def _today(now: float) -> str:
    return dt.datetime.fromtimestamp(now, dt.timezone.utc).strftime("%Y-%m-%d")


def scout_due(now: float, last_run_at: str | None, started_on: str | None, at=SCOUT_AT_UTC) -> bool:
    """True once it is past `at` (UTC) today, the scout has not finished a run today, and the bot has not
    already started one today (a run that crashed is not retried until tomorrow)."""
    t = dt.datetime.fromtimestamp(now, dt.timezone.utc)
    day = t.strftime("%Y-%m-%d")
    if (t.hour, t.minute) < tuple(at):
        return False
    return not str(last_run_at or "").startswith(day) and started_on != day


def maybe_start_scout(root: str, now: float, logger=None):
    """Start tools/market_scout.py in the background if it is due. Returns the process or None."""
    logs, tmp = os.path.join(root, "logs"), os.path.join(root, ".tmp")
    try:
        with open(os.path.join(logs, "market_scout.json"), encoding="utf-8") as f:
            last = ((json.load(f).get("last_run") or {}).get("at"))
    except (OSError, ValueError):
        last = None
    marker = os.path.join(tmp, "scout_started")
    try:
        with open(marker, encoding="utf-8") as f:
            started = f.read().strip()
    except OSError:
        started = None
    if not scout_due(now, last, started):
        return None
    os.makedirs(tmp, exist_ok=True)
    with open(marker, "w", encoding="utf-8") as f:
        f.write(_today(now))
    proc = _spawn(root, "market_scout.py", "market_scout.log", "bot: daily market scout")
    if logger:
        logger.info(f"MARKET SCOUT started (pid {proc.pid}): testing the next new market, log logs/market_scout.log")
    return proc
