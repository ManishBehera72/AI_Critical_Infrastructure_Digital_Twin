"""Maintenance Planning Agent: wraps the existing planner and adds evidence classes."""
from __future__ import annotations

from .. import planner
from ..asset import SENSORS
from .llm import add_explanation
from .state import MaintenanceOutput, jsonable

ACTION_LABELS = {
    "continue": "Continue monitoring",
    "reduce_load": "Reduce transformer loading",
    "maintain": "Schedule maintenance",
}
INSPECT_LABELS = {
    "cooling": "Inspect cooling equipment",
    "insulation": "Inspect insulation",
}


class TransformerMaintenanceAgent:
    """Recommends an action from the other agents' evidence.

    Reuses planner.recommend(). It only submits a recommendation: review_status
    is always 'pending' and nothing is executed or changed on the asset.
    """

    name = "maintenance"

    def __init__(self, narrator=None):
        self.narrator = narrator

    def run(self, twin, *, diagnosis: dict | None = None, prediction: dict | None = None,
            simulation: dict | None = None, days_since_service: float | None = None,
            task: str = "Recommend a maintenance or operational action for engineer review",
            narrator=None) -> dict:
        narrator = narrator if narrator is not None else self.narrator
        result = self._analyze(twin, diagnosis, prediction, simulation, days_since_service)
        result = add_explanation(result, narrator, "maintenance", task)
        return MaintenanceOutput.model_validate(jsonable(result)).model_dump()

    def _analyze(self, twin, diagnosis, prediction, simulation, days_since_service) -> dict:
        rec = planner.recommend(twin, days_since_service)
        action_code = rec["action"]
        title = rec.get("title", "")
        if action_code == "inspect" and rec.get("component") == "sensors":
            recommended = "Investigate sensor"
        elif action_code == "inspect":
            recommended = INSPECT_LABELS.get(rec.get("component"), "Escalate for engineering inspection")
        else:
            recommended = ACTION_LABELS[action_code]
        priority = {"none": "none", "low": "low", "medium": "medium", "high": "high"}.get(rec.get("urgency"), "low")

        target = rec.get("component")
        diag_cat = (diagnosis or {}).get("category")
        overload_override = bool(action_code == "continue" and rec.get("component") is None
                                 and diag_cat == "operational"
                                 and (diagnosis or {}).get("fault_type") == "Overload")
        if overload_override:
            recommended = "Reduce transformer loading"
            title = title or "Reduce transformer loading towards the rated value"
            priority = "medium"
        phase_override = bool(action_code == "continue" and rec.get("component") is None
                              and diag_cat == "phase_imbalance")
        if phase_override:
            phase = (diagnosis or {}).get("affected_phase") or "?"
            recommended = "Investigate phase imbalance"
            title = title or f"Investigate phase imbalance on phase {phase}"
            priority = "high" if (diagnosis or {}).get("severity") in ("high", "critical") else "medium"
        level = twin.level.get(target, "good") if target in twin.level else "good"
        has_sim = bool(simulation and simulation.get("status") == "completed"
                       and (simulation.get("comparison") or {}).get("alternatives"))
        pred_ok = bool(prediction and prediction.get("status") == "completed")
        p30 = ((prediction or {}).get("failure_risk") or {}).get("30d", 0.0) if pred_ok else 0.0
        rul = (prediction or {}).get("rul_estimate") if pred_ok else None

        confirmed = bool((twin.alert is not None and target and diag_cat == "physical"
                          and level in ("serious", "critical")) or diag_cat == "phase_imbalance")
        suspected = bool(twin.alert is not None and target and diag_cat == "physical" and level == "warning")
        predicted_risk = bool(pred_ok and (p30 >= 0.10 or (rul is not None and rul < 60)))
        if confirmed:
            evidence_class = "confirmed_fault"
        elif suspected:
            evidence_class = "suspected_fault"
        elif predicted_risk:
            evidence_class = "predicted_future_risk"
        elif has_sim:
            evidence_class = "simulation_only"
        elif diag_cat == "sensor":
            evidence_class = "sensor_data_quality"
        elif diag_cat == "operational":
            evidence_class = "operational_stress"
        else:
            evidence_class = "normal"
        assessment = dict(
            confirmed_fault=confirmed, suspected_fault=suspected, predicted_future_risk=predicted_risk,
            simulation_only=has_sim, evidence_class=evidence_class,
        )

        reasoning = list(rec.get("reasons", []))
        if diagnosis and diagnosis.get("status") == "completed":
            reasoning.append(
                f"Diagnosis: {diagnosis.get('fault_type') or 'no fault'} "
                f"(category {diagnosis.get('category')}, confidence {diagnosis.get('confidence', 0):.2f})")
        if pred_ok and (twin.alert is not None or action_code != "continue"):
            reasoning.append(
                f"Prediction: failure probability in 30 days {p30:.1%}; RUL median "
                f"{prediction.get('rul_estimate')} days (80% range {prediction.get('rul_range')})")
        if has_sim:
            comp = simulation["comparison"]
            best = comp.get("best_by_failure_risk")
            row = next((r for r in comp.get("alternatives", []) if r["name"] == best), None)
            if row is not None:
                reasoning.append(
                    f"Simulation: '{best}' changes 30-day failure probability by {row['delta_p_fail']:+.2%} and "
                    f"target health by {row['delta_target_health']:+.1f} points versus continuing as now")
        elif simulation and simulation.get("status") == "failed":
            reasoning.append("Simulation results are unavailable for this run; recommendation uses diagnosis and prediction only.")
        if diagnosis and diagnosis.get("category") == "sensor":
            bad = [SENSORS.get(f["sensor"], (f["sensor"],))[0] for f in diagnosis.get("sensor_faults", [])]
            if bad:
                reasoning.append("Unreliable sensor(s): " + ", ".join(bad))
        if overload_override:
            reasoning.append("Diagnosis reports overload above the 1.0 pu rating; lowering load reduces thermal and ageing stress. "
                             "No component damage is confirmed, so this is an operational recommendation.")
        if phase_override:
            reasoning.append("Diagnosis confirms phase imbalance; redistribute single-phase loads across phases A, B and C "
                             "to lower the hottest-phase current and winding hot spot. This is an electrical measurement "
                             "finding, not confirmed winding damage.")

        ex, dn = rec.get("expected"), rec.get("do_nothing")
        if phase_override:
            expected_benefit = ("Rebalancing phases lowers the hottest-phase current and winding hot spot; "
                                "the simulation agent compares rebalancing against load reduction.")
        elif overload_override:
            expected_benefit = ("Reducing load lowers winding and oil temperature and slows insulation ageing; "
                                "the simulation agent compares the load-reduction alternatives.")
        elif action_code == "continue" or ex is None:
            expected_benefit = (f"No intervention needed now; failure probability in 30 days is {p30:.0%}."
                                if pred_ok else "No intervention needed now.")
        else:
            expected_benefit = (f"Against doing nothing, expected cost over {planner.HORIZON} days falls from "
                                f"₹{dn['cost']:.1f} lakh to ₹{ex['cost']:.1f} lakh and failure probability drops "
                                f"from {dn['p_fail']:.0%} to {ex['p_fail']:.0%}.")

        limitations = [
            "This agent only recommends; it does not execute maintenance or change operating conditions. "
            "An engineer must approve, reject or modify the plan.",
            "Cost figures are utility order-of-magnitude estimates in twin/asset.py and must be replaced with "
            "the owner's figures.",
        ]
        if diag_cat == "sensor" or (diagnosis and diagnosis.get("sensor_faults")):
            limitations.append("Confidence is reduced because one or more sensors are excluded.")

        diag_ev = {}
        if diagnosis and diagnosis.get("status") == "completed":
            diag_ev = dict(fault_type=diagnosis.get("fault_type"), category=diagnosis.get("category"),
                           affected_component=diagnosis.get("affected_component"),
                           severity=diagnosis.get("severity"), confidence=diagnosis.get("confidence"),
                           evidence=list(diagnosis.get("evidence", []))[:4])
        pred_ev = {}
        if pred_ok:
            pred_ev = dict(failure_risk_30d=p30, rul_estimate=prediction.get("rul_estimate"),
                           rul_range=prediction.get("rul_range"),
                           highest_risk_component=prediction.get("highest_risk_component"),
                           contributing_factors=list(prediction.get("contributing_factors", []))[:4])
        sim_ev = {}
        if has_sim:
            sim_ev = dict(target_component=simulation["comparison"].get("target_component"),
                          baseline_p_fail=simulation["comparison"].get("baseline_p_fail"),
                          alternatives=simulation["comparison"].get("alternatives"),
                          best_by_failure_risk=simulation["comparison"].get("best_by_failure_risk"))
        elif simulation and simulation.get("status") == "failed":
            sim_ev = dict(status="failed", limitations=simulation.get("limitations", []))

        return dict(
            agent=self.name, status="completed", recommended_action=recommended, priority=priority,
            reasoning=reasoning, diagnostic_evidence=diag_ev, prediction_evidence=pred_ev,
            simulation_evidence=sim_ev, expected_benefit=expected_benefit, review_status="pending",
            action_code=action_code, title=title, component=rec.get("component"),
            suggested_plan=dict(day=rec.get("day"), load=rec.get("load"),
                                expected=rec.get("expected"), do_nothing=rec.get("do_nothing")),
            options=list(rec.get("options", []))[:8], assessment=assessment,
            approval_required=True, executed=False, limitations=limitations,
        )
