"""Diagnosis Agent: wraps the existing twin diagnosis, sensor checks and evidence."""
from __future__ import annotations

import numpy as np

from ..asset import COMPONENTS, SENSOR_NAMES, SENSORS
from .llm import add_explanation
from .state import DiagnosisOutput, jsonable

FAULT_TYPE = {
    "cooling": "Cooling degradation",
    "oil": "Oil leak / moisture ingress",
    "winding": "Winding hot-spot abnormality",
    "insulation": "Insulation degradation",
    "core": "Loose core",
}
SENSOR_FAULT_TYPE = {
    "stuck": "Frozen sensor",
    "missing": "Missing sensor",
    "drifting": "Drifting sensor",
    "noisy": "Noisy sensor",
}
SENSOR_WHY = {
    "missing": "no valid data for 2 h",
    "stuck": "value frozen for 2 h",
    "noisy": "noise far above the sensor's normal level",
    "drifting": "disagrees with every related signal, which still agree with each other",
}
SEVERITY = {"warning": "moderate", "serious": "high", "critical": "critical"}


class TransformerDiagnosisAgent:
    """Determines what is wrong and which component is affected.

    Reuses twin.alert, twin.probs, twin.level, twin.evidence, twin.causal_paths,
    twin.sensor_state and twin.confidence. It does not run its own detector.
    """

    name = "diagnosis"

    def __init__(self, narrator=None):
        self.narrator = narrator

    def run(self, twin, *, phase_data: dict | None = None,
            task: str = "Diagnose the current transformer condition", narrator=None) -> dict:
        narrator = narrator if narrator is not None else self.narrator
        result = self._analyze(twin, phase_data)
        result = add_explanation(result, narrator, "diagnosis", task)
        return DiagnosisOutput.model_validate(jsonable(result)).model_dump()

    def _analyze(self, twin, phase_data=None) -> dict:
        sensor_state = {s: v["status"] for s, v in twin.sensor_state.items()}
        bad = {s: st for s, st in sensor_state.items() if st != "ok"}
        sensor_faults = [dict(sensor=s, status=st, label=SENSORS[s][0],
                              reason=SENSOR_WHY.get(st, "flagged as unreliable")) for s, st in bad.items()]
        reliability = {s: dict(status=st, reliable=st == "ok") for s, st in sensor_state.items()}
        load, _volt, ambient = (float(v) for v in twin.last_ctx[:3])
        profile_peak = float(np.max(twin.profile[:, 0])) if len(twin.profile) else load
        limitations = [
            "Covers the five modelled component faults (cooling, oil, winding, insulation, core), phase imbalance "
            "and the five sensor fault modes; other sudden electrical events are not modelled.",
        ]
        if twin.ctx_bad:
            limitations.append("Context readings were invalid (" + ", ".join(twin.ctx_bad)
                               + "); the twin used its learned hourly profile for them.")
        if not twin.sensor_checks:
            limitations.append("Sensor checks are disabled on this twin; sensor faults may not be detected.")
        evidence: list[str] = []
        ph = phase_data or {}
        unbalance = float(ph.get("imbalance_pct", 0.0)) if ph else 0.0

        if unbalance >= 2.0 and ph.get("currents_a"):
            phase = ph.get("affected_phase") or "?"
            sev = ph.get("severity", "low")
            cur = ph.get("currents_a", [])
            evidence = [
                f"Phase currents A/B/C: {cur[0]:.1f} / {cur[1]:.1f} / {cur[2]:.1f} A; phase {phase} is highest "
                f"({max(cur):.1f} A)",
                f"Current unbalance {unbalance:.1f}% of the mean phase current; negative-sequence ratio "
                f"{ph.get('negative_sequence_pct', 0.0):.1f}%",
                "Guides: above 2% needs attention, above 5% is significant, above 15% is severe",
            ]
            if twin.alert is not None:
                evidence.append(f"The twin also reports an asset alert on {twin.alert['component']}; this can be the "
                                "thermal result of the hottest phase")
                limitations.append("The hottest-phase winding thermal effect is also visible to the twin as increased "
                                   "winding temperature and damage evidence.")
            if bad:
                limitations.append(f"{len(bad)} sensor(s) excluded from health scoring; confidence is reduced.")
            limitations.append("Phase diagnosis uses per-phase current measurements and the three-phase load-sharing "
                               "model; confidence reflects the twin's data quality.")
            return dict(
                agent=self.name, status="completed", fault_detected=True, category="phase_imbalance",
                fault_type="Phase imbalance", affected_component="winding", affected_phase=phase,
                severity=sev, confidence=round(float(twin.confidence()), 4), evidence=evidence,
                sensor_reliability=reliability, sensor_faults=sensor_faults, limitations=limitations,
                phase_unbalance_pct=unbalance,
                negative_sequence_pct=float(ph.get("negative_sequence_pct", 0.0)),
                phase_currents_a=list(cur), phase_voltages_v=list(ph.get("voltages_v", [])),
            )

        if twin.alert is not None:
            comp = twin.alert["component"]
            confidence = float(twin.probs.get(comp, 0.0)) * twin.confidence()
            evidence = list(twin.evidence(comp))
            evidence.append(f"Persistent anomaly: composite score {twin.score:.2f} (1.0 is the alert threshold)")
            for p in twin.causal_paths():
                evidence.append(f"Causal path: {p['cause']} -> {p['effect']} ({p['mechanism']})")
            if bad:
                limitations.append(f"{len(bad)} sensor(s) excluded from health scoring; confidence is reduced.")
            return dict(
                agent=self.name, status="completed", fault_detected=True, category="physical",
                fault_type=FAULT_TYPE[comp], affected_component=comp,
                severity=SEVERITY.get(twin.level.get(comp, "warning"), "moderate"),
                confidence=round(float(np.clip(confidence, 0.0, 1.0)), 4),
                evidence=evidence, sensor_reliability=reliability, sensor_faults=sensor_faults,
                limitations=limitations,
            )

        if bad:
            for f in sensor_faults:
                evidence.append(f"{f['label']} ({f['sensor']}): {f['reason']}; sensor excluded from health scoring")
            if twin.score >= 1.0:
                evidence.append(f"Residuals are inconsistent ({twin.misfit:.2f} x consistency limit), so the "
                                "abnormality points to data quality, not to a damaged component")
            else:
                evidence.append("Remaining reliable signals agree with a healthy asset")
            limitations.append("Sensor-only finding: transformer health is estimated from the remaining reliable signals.")
            first = sensor_faults[0]
            return dict(
                agent=self.name, status="completed", fault_detected=True, category="sensor",
                fault_type=SENSOR_FAULT_TYPE.get(first["status"], "Sensor fault"),
                affected_component=None, severity="low",
                confidence=round(float(twin.confidence()), 4), evidence=evidence,
                sensor_reliability=reliability, sensor_faults=sensor_faults, limitations=limitations,
            )

        overload = load >= 1.0 or profile_peak >= 1.15
        hot_ambient = ambient >= 38.0
        if overload or hot_ambient:
            if overload:
                fault_type = "Overload"
                severity = "high" if profile_peak >= 1.4 else "moderate" if profile_peak >= 1.2 else "low"
                evidence.append(f"Load is {load:.2f} pu now; recent hourly profile peaks at {profile_peak:.2f} pu "
                                "(1.0 pu is rated load)")
            else:
                fault_type = "High ambient temperature"
                severity = "high" if ambient >= 42 else "moderate"
            if hot_ambient:
                evidence.append(f"Ambient temperature is {ambient:.1f} C")
            evidence.append(f"Composite anomaly score {twin.score:.2f}; no component shows clear damage")
            limitations.append("Operational stress only: no component damage is statistically clear, so this is "
                               "not classified as an asset fault.")
            return dict(
                agent=self.name, status="completed", fault_detected=True, category="operational",
                fault_type=fault_type, affected_component=None, severity=severity,
                confidence=round(float(twin.confidence()), 4), evidence=evidence,
                sensor_reliability=reliability, sensor_faults=[], limitations=limitations,
            )

        evidence = ["All monitored signals agree with expected healthy behaviour for the present load and weather",
                    f"Composite anomaly score {twin.score:.2f}; alert = {twin.alert is not None}"]
        limitations.append("No physical, sensor or operational abnormality was found at this time.")
        return dict(
            agent=self.name, status="completed", fault_detected=False, category="none",
            fault_type=None, affected_component=None, severity="none",
            confidence=round(float(twin.confidence()), 4), evidence=evidence,
            sensor_reliability=reliability, sensor_faults=[], limitations=limitations,
        )
