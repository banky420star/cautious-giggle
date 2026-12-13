import datetime as dt

from Python.daily_jobs import scout_due


def _t(h, m, day=24):
    return dt.datetime(2026, 11, day, h, m, tzinfo=dt.timezone.utc).timestamp()


def test_scout_runs_once_a_day_after_0715_utc():
    assert not scout_due(_t(7, 10), None, None)                                   # too early
    assert scout_due(_t(7, 15), None, None)                                       # due
    assert scout_due(_t(12, 0), "2026-11-23T07:20:00Z", "2026-11-23")             # yesterday's run: due again
    assert not scout_due(_t(12, 0), "2026-11-24T07:20:00Z", "2026-11-24")         # already ran today
    assert not scout_due(_t(12, 0), "2026-11-23T07:20:00Z", "2026-11-24")         # started today (crashed): wait
    assert scout_due(_t(7, 16, day=25), "2026-11-24T07:20:00Z", "2026-11-24")     # next day


def _local(y, m, d, h, mi):
    return dt.datetime(y, m, d, h, mi).timestamp()


def test_daily_pnl_report_runs_once_a_day_after_0005_local_time():
    from Python.daily_jobs import daily_pnl_due
    assert not daily_pnl_due(_local(2026, 12, 13, 0, 3), None)                     # too early
    assert daily_pnl_due(_local(2026, 12, 13, 0, 5), None)                          # due
    assert daily_pnl_due(_local(2026, 12, 13, 9, 0), "2026-12-12")                 # the bot came up later that day
    assert not daily_pnl_due(_local(2026, 12, 13, 9, 0), "2026-12-13")             # already started today
    assert daily_pnl_due(_local(2026, 12, 14, 0, 6), "2026-12-13")                 # next day


def test_daily_pnl_report_is_started_once_and_gets_the_bots_settings(tmp_path, monkeypatch):
    import Python.daily_jobs as dj
    calls = []
    monkeypatch.setattr(dj, "_spawn", lambda root, script, log, line: calls.append((script, log, line)) or "proc")
    (tmp_path / "logs").mkdir()
    now = _local(2026, 12, 13, 14, 30)

    assert dj.maybe_start_daily_pnl(str(tmp_path), _local(2026, 12, 13, 0, 2)) is None   # before 00:05
    assert dj.maybe_start_daily_pnl(str(tmp_path), now) == "proc"
    assert dj.maybe_start_daily_pnl(str(tmp_path), now) is None                         # once a day
    assert calls == [("daily_pnl.py", "daily_pnl.log", "bot: daily P&L report")]
    assert (tmp_path / ".tmp" / "daily_pnl_started").read_text().strip() == "2026-12-13"

    assert dj.maybe_start_daily_pnl(str(tmp_path), _local(2026, 12, 14, 0, 6)) == "proc"   # the next day
    assert len(calls) == 2


def test_scout_still_starts_the_same_way(tmp_path, monkeypatch):
    import Python.daily_jobs as dj
    calls = []
    monkeypatch.setattr(dj, "_spawn", lambda root, script, log, line: calls.append((script, log)) or "proc")
    (tmp_path / "logs").mkdir()
    assert dj.maybe_start_scout(str(tmp_path), _t(7, 16)) == "proc"
    assert calls == [("market_scout.py", "market_scout.log")]
    assert (tmp_path / ".tmp" / "scout_started").read_text().strip() == "2026-11-24"
