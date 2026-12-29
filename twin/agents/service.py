"""Service helper that runs the orchestrator on the live Engine state.

Agents report while the simulation runs: `maybe_auto_run` is called by the server
loop. It re-runs the workflow when the live state changes in a meaningful way
(new alert, sensor status, phase imbalance, component level, or every couple of
asset days). The Engine and the existing dashboard logic are unchanged.
"""
from __future__ import annotations

import threading
import time

from ..asset import COMPONENTS
from .orchestrator import TransformerAgentOrchestrator


class AgentService:
    def __init__(self, engine, history_limit: int = 200, auto_interval_s: float = 2.5,
                 day_bucket_days: float = 2.0):
        self.engine = engine
        self.orchestrator = TransformerAgentOrchestrator()
        self.history_limit = history_limit
        self.auto_interval_s = auto_interval_s
        self.day_bucket_days = day_bucket_days
        self._runs: list[dict] = []
        self._lock = threading.Lock()
        self._auto_busy = False
        self._last_auto_sig = None
        self._last_auto_at = 0.0

    # ---- one run ------------------------------------------------------------
    def run(self, what_if: list[dict] | None = None, use_llm: bool = False,
            run_id: str | None = None, auto: bool = False, trigger: str | None = None) -> dict:
        # Hold the engine lock so the twin state is consistent during the run.
        with self.engine.lock:
            twin = self.engine.twin
            days = self.engine.days_since_service()
            phases = self.engine.phase_state()
            history = [dict(d=r["d"], h=r["h"]) for r in self.engine.history[-200:]]
            asset_day = self.engine.day
            version = self.engine.version
            state = self.orchestrator.run(twin, history=history, days_since_service=days,
                                          what_if=what_if, phase_data=phases, use_llm=use_llm, run_id=run_id)
        state["run_mode"] = "live" if auto else "manual"
        state["trigger"] = trigger or ("Manual run on the current state" if not auto
                                       else "Live report while the simulation runs")
        state["asset_day"] = round(float(asset_day), 3)
        state["engine_version"] = int(version)
        with self._lock:
            self._runs.append(state)
            self._runs = self._runs[-self.history_limit:]
        return state

    # ---- live automatic runs -------------------------------------------------
    def _live_signature(self):
        """Meaningful live-state signature. Caller must hold engine.lock."""
        e = self.engine
        t = e.twin
        ph = e.phase_state() or {}
        alert = (t.alert or {}).get("component")
        sensors = tuple((s, v["status"]) for s, v in t.sensor_state.items() if v["status"] != "ok")
        levels = tuple(t.level[c] for c in COMPONENTS)
        bucket = int(e.day // self.day_bucket_days)
        sig = (e.version, alert, sensors, levels, ph.get("severity"), ph.get("affected_phase"), bucket)
        parts = [f"day {e.day:.1f}"]
        if alert:
            parts.append(f"alert on {alert}")
        if sensors:
            parts.append("sensor " + ", ".join(f"{s} {st}" for s, st in sensors))
        if ph.get("severity") not in (None, "none") and ph.get("affected_phase"):
            parts.append(f"{ph['severity']} phase imbalance on {ph.get('affected_phase')}")
        if len(parts) == 1:
            parts.append("monitoring update")
        return sig, "Live: " + " · ".join(parts)

    def maybe_auto_run(self) -> dict | None:
        """Run once for a changed live state while the simulation is running."""
        with self._lock:
            if self._auto_busy:
                return None
        with self.engine.lock:
            if not self.engine.running:
                return None
            sig, label = self._live_signature()
            if sig == self._last_auto_sig:
                return None
            if time.monotonic() - self._last_auto_at < self.auto_interval_s:
                return None
            self._auto_busy = True
            self._last_auto_sig = sig
            self._last_auto_at = time.monotonic()
        try:
            return self.run(auto=True, trigger=label)
        finally:
            with self._lock:
                self._auto_busy = False

    # ---- views -----------------------------------------------------------------
    def latest(self) -> dict | None:
        with self._lock:
            return self._runs[-1] if self._runs else None

    def history(self) -> list[dict]:
        with self._lock:
            return list(reversed(self._runs))

    def trend(self, limit: int = 120) -> list[dict]:
        """Compact list of run summaries for the live agent graphs."""
        with self._lock:
            runs = self._runs[-limit:]
        out = []
        for s in runs:
            d = s.get("diagnosis_result") or {}
            p = s.get("prediction_result") or {}
            m = s.get("maintenance_result") or {}
            fr = p.get("failure_risk") or {}
            rr = p.get("rul_range") or [None, None]
            health = (s.get("twin_state") or {}).get("health") or {}
            out.append(dict(
                run_id=s.get("run_id"), asset_day=s.get("asset_day"),
                engine_version=s.get("engine_version"), run_mode=s.get("run_mode"),
                trigger=s.get("trigger"), timestamp=s.get("timestamp"),
                workflow_status=s.get("workflow_status"),
                fault_type=d.get("fault_type"), category=d.get("category"),
                affected_component=d.get("affected_component"), affected_phase=d.get("affected_phase"),
                phase_unbalance_pct=d.get("phase_unbalance_pct"), severity=d.get("severity"),
                confidence=d.get("confidence"),
                risk_7d=fr.get("7d"), risk_14d=fr.get("14d"), risk_30d=fr.get("30d"),
                rul_median=p.get("rul_estimate"),
                rul_p10=rr[0] if len(rr) == 2 else None,
                rul_p90=rr[1] if len(rr) == 2 else None,
                anomaly_score=(s.get("twin_state") or {}).get("score"),
                weakest_health=(min(health.values()) if health else None),
                recommended_action=m.get("recommended_action"), priority=m.get("priority"),
                evidence_class=(m.get("assessment") or {}).get("evidence_class"),
                orchestration_ms=s.get("orchestration_ms"),
            ))
        return out
