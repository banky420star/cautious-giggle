"""Lifting a risk halt by hand: the dashboard clears the saved halt, the running bot takes it without a restart."""
import json
import os

from Python.risk_supervisor import RiskSupervisor


def _write(path, **state):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"halt_until": "2030-01-01T00:00:00+00:00", "last_trade_at": {"XAUUSDm": "2029-01-01T00:00:00+00:00"},
                   **state}, f)


def test_bot_takes_a_lifted_halt_from_its_state_file(tmp_path, monkeypatch):
    path = str(tmp_path / "risk_state.json")
    _write(path)
    sup = RiskSupervisor({})
    monkeypatch.setattr(sup, "_state_path", lambda: path)
    sup._load_state()
    sup._state_mtime = sup._file_mtime()
    assert sup.halt_until is not None

    assert sup.refresh_halt() is False          # nothing changed
    _write(path)                                # the file changed but still carries the halt
    assert sup.refresh_halt() is False and sup.halt_until is not None

    _write(path, halt_until=None)               # the operator lifts it
    assert sup.refresh_halt() is True and sup.halt_until is None
    assert sup.refresh_halt() is False         # once only

    sup.mark_trade("BTCUSDm")                  # the bot's next save must not bring the halt back
    reloaded = RiskSupervisor({})
    monkeypatch.setattr(reloaded, "_state_path", lambda: path)
    reloaded._load_state()
    assert reloaded.halt_until is None


def test_a_halt_nobody_lifted_stays_on(tmp_path, monkeypatch):
    path = str(tmp_path / "risk_state.json")
    _write(path)
    sup = RiskSupervisor({})
    monkeypatch.setattr(sup, "_state_path", lambda: path)
    sup._load_state()
    sup._state_mtime = 0.0                      # as if the file changed since the bot started
    assert sup.refresh_halt() is False and sup.halt_until is not None


def test_dashboard_lifts_the_saved_halt(tmp_path, monkeypatch):
    import tools.web_dashboard as w
    monkeypatch.setattr(w, "ROOT", str(tmp_path))
    monkeypatch.setenv("EXNESS_ACCOUNT_ID", "11001127744")
    os.makedirs(tmp_path / "logs")
    path = tmp_path / "logs" / "risk_supervisor_state_11001127744.json"
    _write(str(path), halt_until="2030-01-01T00:00:00+00:00")
    assert w._risk_halted() == (True, "2030-01-01T00:00:00+00:00")

    sup = RiskSupervisor({})                     # the bot is already running with this halt in memory
    monkeypatch.setattr(sup, "_state_path", lambda: str(path))
    sup._load_state()

    wrong = w.lift_risk_halt("lift")           # the phrase is required: no half-pressed lift
    assert not wrong["ok"] and json.load(open(path))["halt_until"] == "2030-01-01T00:00:00+00:00"
    assert sup.refresh_halt() is False and sup.halt_until is not None   # the bot's own attempt changed nothing

    done = w.lift_risk_halt("  lift halt ")
    assert done["ok"] and done["was_until"] == "2030-01-01T00:00:00+00:00"
    state = json.load(open(path))
    assert state["halt_until"] is None and state["last_trade_at"]     # the rest of the file is kept
    assert w._risk_halted() == (False, None)
    assert not w.lift_risk_halt("LIFT HALT")["ok"]   # nothing left to lift

    audit = [json.loads(x) for x in open(tmp_path / "logs" / "audit_events.jsonl")]
    assert audit[-1]["event"] == "risk_halt_lifted" and audit[-1]["payload"]["where"] == "dashboard"

    monkeypatch.setattr(sup, "_state_mtime", 0.0)
    assert sup.refresh_halt() is True and sup.halt_until is None   # picked up on the next loop, no restart


def test_lift_does_not_touch_an_expired_or_missing_halt(tmp_path, monkeypatch):
    import tools.web_dashboard as w
    monkeypatch.setattr(w, "ROOT", str(tmp_path))
    monkeypatch.delenv("EXNESS_ACCOUNT_ID", raising=False)
    assert not w.lift_risk_halt("LIFT HALT")["ok"]
    os.makedirs(tmp_path / "logs")
    path = tmp_path / "logs" / "risk_supervisor_state_777.json"
    _write(str(path), halt_until="2020-01-01T00:00:00+00:00")
    assert not w.lift_risk_halt("LIFT HALT")["ok"]
    assert json.load(open(path))["halt_until"] == "2020-01-01T00:00:00+00:00"
