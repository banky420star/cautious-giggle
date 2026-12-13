from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from dataclasses import dataclass


@dataclass
class RiskDecision:
    allowed: bool
    reason: str
    # When set, trade this (capped) target instead of the requested one.
    target: float | None = None


class RiskSupervisor:
    """
    Deterministic live-trade circuit breaker layer. This complements RiskEngine
    with portfolio and market-state checks before a new exposure is sent.
    """

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        risk_cfg = cfg.get("risk", {}) if isinstance(cfg, dict) else {}
        trading_cfg = cfg.get("trading", {}) if isinstance(cfg, dict) else {}
        supervisor_cfg = risk_cfg.get("supervisor", {}) if isinstance(risk_cfg.get("supervisor", {}), dict) else {}
        self.symbol_profiles = trading_cfg.get("symbol_profiles", {}) or {}

        self.enabled = bool(supervisor_cfg.get("enabled", True))
        self.max_daily_loss = float(supervisor_cfg.get("max_daily_loss", risk_cfg.get("max_daily_loss", 100.0)))
        self.max_drawdown_pct = float(
            supervisor_cfg.get("max_drawdown_pct", risk_cfg.get("max_drawdown_pct_guard", trading_cfg.get("max_drawdown", 8.0)))
        )
        self.max_symbol_exposure = float(supervisor_cfg.get("max_symbol_exposure", risk_cfg.get("max_symbol_exposure", 0.35)))
        self.max_total_exposure = float(supervisor_cfg.get("max_total_exposure", risk_cfg.get("max_total_exposure", 1.2)))
        self.max_open_positions = int(supervisor_cfg.get("max_open_positions", risk_cfg.get("max_open_positions", 6)))
        self.max_positions_per_symbol = int(
            supervisor_cfg.get("max_positions_per_symbol", risk_cfg.get("max_positions_per_symbol", 3))
        )
        self.min_trade_interval_sec = int(supervisor_cfg.get("min_trade_interval_sec", 45))
        self.max_spread_bps = float(supervisor_cfg.get("max_spread_bps", trading_cfg.get("max_spread_bps", 25.0)))
        self.max_confidence_gap = float(supervisor_cfg.get("max_confidence_gap", 1.0))

        self.last_trade_at_by_symbol: dict[str, dt.datetime] = {}
        self.halt_until: dt.datetime | None = None
        self._load_state()
        self._state_mtime = self._file_mtime()

    def _file_mtime(self) -> float:
        """Time of the last change to the state file (0 when it does not exist)."""
        try:
            return os.path.getmtime(self._state_path())
        except OSError:
            return 0.0

    def refresh_halt(self) -> bool:
        """Take the halt from the state file, so an operator who lifted it there (the dashboard's
        "Lift halt") is heard without a restart. True only when a halt ended this call. The bot's
        own saves move the file too: those still carry a halt, so nothing is lifted by them."""
        mtime = self._file_mtime()
        if self.halt_until is None or mtime <= self._state_mtime:
            return False
        self._state_mtime = mtime
        try:
            with open(self._state_path(), "r", encoding="utf-8") as f:
                still_halted = bool((json.load(f) or {}).get("halt_until"))
        except (OSError, ValueError):
            return False
        if still_halted:
            return False
        was_until = self.halt_until
        self.halt_until = None
        try:
            from loguru import logger
            logger.warning(f"RISK HALT LIFTED | was until {was_until.isoformat()}: the operator lifted it, new trades allowed")
        except Exception:
            pass
        return True

    def _state_path(self) -> str:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # One halt file per broker account, so a halt on the live account never blocks demo (and vice versa).
        acct = "".join(c for c in str(os.environ.get("EXNESS_ACCOUNT_ID", "")) if c.isalnum())
        name = f"risk_supervisor_state_{acct}.json" if acct else "risk_supervisor_state.json"
        return os.path.join(os.environ.get("AGI_LOG_DIR") or os.path.join(project_root, "logs"), name)

    def _save_state(self) -> None:
        try:
            state_path = self._state_path()
            os.makedirs(os.path.dirname(state_path), exist_ok=True)
            state = {
                "halt_until": self.halt_until.isoformat() if self.halt_until else None,
                "last_trade_at": {k: v.isoformat() for k, v in self.last_trade_at_by_symbol.items()},
            }
            dir_name = os.path.dirname(state_path)
            with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False, suffix=".tmp") as tmp:
                json.dump(state, tmp)
                tmp_path = tmp.name
            os.replace(tmp_path, state_path)
        except Exception:
            pass

    def _load_state(self) -> None:
        try:
            state_path = self._state_path()
            if not os.path.exists(state_path):
                return
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f)
            halt_until_str = state.get("halt_until")
            if halt_until_str:
                self.halt_until = dt.datetime.fromisoformat(halt_until_str)
            for k, v in (state.get("last_trade_at") or {}).items():
                self.last_trade_at_by_symbol[str(k)] = dt.datetime.fromisoformat(v)
        except Exception:
            pass

    def _symbol_profile(self, symbol: str) -> dict:
        profile = self.symbol_profiles.get(str(symbol), {})
        return profile if isinstance(profile, dict) else {}

    def _now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc)

    def mark_trade(self, symbol: str):
        self.last_trade_at_by_symbol[str(symbol)] = self._now()
        self._save_state()

    def enforce_halt(self, minutes: int, reason: str) -> RiskDecision:
        self.halt_until = self._now() + dt.timedelta(minutes=max(1, int(minutes)))
        self._save_state()
        try:
            from loguru import logger
            logger.warning(f"RISK HALT | {reason} -> no new trades until {self.halt_until.isoformat()}")
        except Exception:
            pass
        return RiskDecision(False, reason)

    def allow_trade(
        self,
        *,
        symbol: str,
        target_exposure: float,
        confidence: float,
        spread_bps: float | None,
        snapshot: dict,
        symbol_positions: int,
        total_positions: int,
        current_symbol_exposure: float,
        total_exposure: float,
        drawdown_pct: float,
    ) -> RiskDecision:
        if not self.enabled:
            return RiskDecision(True, "disabled")

        target = float(target_exposure)
        current = float(current_symbol_exposure)
        # Pure reduction (same side, smaller or flat) is always allowed. A sign flip is a
        # new entry and must pass every check below.
        if target == 0.0 or (target * current > 0.0 and abs(target) <= abs(current)):
            return RiskDecision(True, "risk_reduction")

        symbol_profile = self._symbol_profile(symbol)
        max_positions_per_symbol = int(symbol_profile.get("max_positions_per_symbol", self.max_positions_per_symbol))
        max_symbol_exposure = float(symbol_profile.get("max_symbol_exposure", self.max_symbol_exposure))
        max_spread_bps = float(symbol_profile.get("max_spread_bps", self.max_spread_bps))
        min_trade_interval_sec = int(symbol_profile.get("min_trade_interval_sec", self.min_trade_interval_sec))

        now = self._now()
        if self.halt_until and now < self.halt_until:
            return RiskDecision(False, f"halt_until {self.halt_until.isoformat()}")

        pnl_today = float(snapshot.get("pnl_today", 0.0) or 0.0)
        if pnl_today <= -abs(self.max_daily_loss):
            return self.enforce_halt(24 * 60, f"daily_loss {pnl_today:.2f} <= -{abs(self.max_daily_loss):.2f}")

        if drawdown_pct >= self.max_drawdown_pct:
            return self.enforce_halt(24 * 60, f"drawdown_pct {drawdown_pct:.2f} >= {self.max_drawdown_pct:.2f}")

        if total_positions >= self.max_open_positions and abs(target_exposure) > 0.0:
            return RiskDecision(False, f"max_open_positions {total_positions} >= {self.max_open_positions}")

        if symbol_positions >= max_positions_per_symbol and abs(target_exposure) > abs(current_symbol_exposure):
            return RiskDecision(False, f"max_positions_per_symbol {symbol_positions} >= {max_positions_per_symbol}")

        # Exposure limits scale the target down instead of rejecting it, so a strong
        # signal still trades at the largest size the limits allow.
        capped = float(target_exposure)
        cap_reasons = []
        if abs(capped) > max_symbol_exposure:
            capped = max_symbol_exposure if capped > 0 else -max_symbol_exposure
            cap_reasons.append(f"symbol_cap {max_symbol_exposure:.3f}")
        other_exposure = max(0.0, float(total_exposure) - abs(float(current_symbol_exposure)))
        room = max(0.0, self.max_total_exposure - other_exposure)
        if abs(capped) > room:
            capped = room if capped > 0 else -room
            cap_reasons.append(f"total_cap room={room:.3f}")
        if abs(capped) < 1e-9:
            return RiskDecision(False, f"no_exposure_room total={total_exposure:.3f} max={self.max_total_exposure:.3f}")
        if capped * float(current_symbol_exposure) > 0 and abs(capped) <= abs(float(current_symbol_exposure)):
            return RiskDecision(True, "capped_to_current " + ",".join(cap_reasons), target=capped)

        if spread_bps is not None and float(spread_bps) > max_spread_bps:
            return RiskDecision(False, f"spread_bps {float(spread_bps):.2f} > {max_spread_bps:.2f}")

        conf = float(confidence)
        if conf < 0.0 or conf > self.max_confidence_gap:
            return RiskDecision(False, f"confidence {conf:.3f} outside range")

        last_trade_at = self.last_trade_at_by_symbol.get(str(symbol))
        if last_trade_at is not None:
            elapsed = (now - last_trade_at).total_seconds()
            if elapsed < min_trade_interval_sec:
                return RiskDecision(False, f"cooldown {elapsed:.0f}s < {min_trade_interval_sec}s")

        if cap_reasons:
            return RiskDecision(True, "capped " + ",".join(cap_reasons), target=capped)
        return RiskDecision(True, "ok")
