"""Shared state, output contracts and small helpers for the agent layer.

The agent layer only reads the twin object. It must never import the simulator
or read ground-truth labels (NFR-06 is kept for the new code too).
"""
from __future__ import annotations

import math
import operator
import time
from typing import Annotated, Any, TypedDict

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..asset import COMPONENTS, CONTEXT, SENSOR_NAMES, SENSORS

AGENT_ORDER = ("diagnosis", "prediction", "simulation", "maintenance")
WORKFLOW_STATUSES = ("running", "completed", "completed_normal", "completed_partial", "failed")


def jsonable(value: Any) -> Any:
    """Convert NumPy values and non-finite floats into plain JSON values."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class _Output(BaseModel):
    """Base output contract. Extra fields are allowed for explanations and metadata."""
    model_config = ConfigDict(extra="allow")

    agent: str
    status: str


class DiagnosisOutput(_Output):
    agent: str = "diagnosis"
    status: str = "completed"
    fault_detected: bool = False
    fault_type: str | None = None
    affected_component: str | None = None
    severity: str = "none"
    confidence: float = 0.0
    evidence: list = Field(default_factory=list)
    sensor_reliability: dict = Field(default_factory=dict)
    limitations: list = Field(default_factory=list)
    category: str = "none"
    sensor_faults: list = Field(default_factory=list)


class PredictionOutput(_Output):
    agent: str = "prediction"
    status: str = "completed"
    failure_risk: dict = Field(default_factory=dict)
    prediction_horizon: str = ""
    rul_estimate: float | None = None
    rul_range: list | None = None
    degradation_trend: dict = Field(default_factory=dict)
    contributing_factors: list = Field(default_factory=list)
    model_version: str = ""
    limitations: list = Field(default_factory=list)


class SimulationOutput(_Output):
    agent: str = "simulation"
    status: str = "completed"
    scenario_id: str = ""
    baseline_results: dict = Field(default_factory=dict)
    alternative_results: list = Field(default_factory=list)
    comparison: dict = Field(default_factory=dict)
    execution_time_ms: float = 0.0
    limitations: list = Field(default_factory=list)


class MaintenanceOutput(_Output):
    agent: str = "maintenance"
    status: str = "completed"
    recommended_action: str = ""
    priority: str = "none"
    reasoning: list = Field(default_factory=list)
    diagnostic_evidence: dict = Field(default_factory=dict)
    prediction_evidence: dict = Field(default_factory=dict)
    simulation_evidence: dict = Field(default_factory=dict)
    expected_benefit: str = ""
    review_status: str = "pending"


class AgentState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes."""
    run_id: str
    asset_id: str
    timestamp: str
    telemetry: dict
    twin_state: dict
    diagnosis_result: dict | None
    prediction_result: dict | None
    simulation_results: dict | None
    maintenance_result: dict | None
    agent_status: dict
    execution_log: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    workflow_status: str
    final_decision: dict | None
    routing: Annotated[list, operator.add]
    orchestration_ms: float
    orchestration_overhead_ms: float


def telemetry_from_twin(twin, phase_data: dict | None = None) -> dict:
    """Latest readings and context as seen by the twin (no ground truth)."""
    sensors = {}
    for j, s in enumerate(SENSOR_NAMES):
        y = float(twin.y[j]) if np.isfinite(twin.y[j]) else None
        sensors[s] = dict(
            value=y,
            expected=float(twin.expected[j]) if np.isfinite(twin.expected[j]) else None,
            unit=SENSORS[s][1],
            status=twin.sensor_state[s]["status"],
            reliable=twin.sensor_state[s]["status"] == "ok",
        )
    out = dict(
        t_h=float(twin.t_h),
        context={c: float(v) for c, v in zip(CONTEXT, twin.last_ctx)},
        sensors=sensors,
        invalid_context=list(twin.ctx_bad),
    )
    if phase_data:
        out["phases"] = phase_data
    return out


def twin_state_summary(twin) -> dict:
    """Compact view of the existing digital-twin belief."""
    return dict(
        t_h=float(twin.t_h),
        alert=dict(twin.alert) if twin.alert else None,
        score=float(twin.score),
        confidence=float(twin.confidence()),
        hotspot_c=float(getattr(twin, "hotspot", float("nan"))),
        top_oil_c=float(getattr(twin, "top_oil", float("nan"))),
        health={c: float(v) for c, v in twin.health().items()},
        damage={c: float(v) for c, v in zip(COMPONENTS, twin.damage)},
        damage_sd={c: float(v) for c, v in zip(COMPONENTS, twin.damage_sd)},
        level=dict(twin.level),
        degrading=[c for c, f in zip(COMPONENTS, twin.degrading()) if f],
        probs=dict(twin.probs),
        sensor_state={s: dict(v) for s, v in twin.sensor_state.items()},
        causal_paths=twin.causal_paths(),
    )


def log_entry(agent: str, task: str, status: str, t0: float, inputs: dict,
              output: Any = None, error: str | None = None) -> dict:
    """One audit record for the execution log."""
    return dict(
        agent=agent,
        task=task,
        status=status,
        inputs=jsonable(inputs),
        output=jsonable(output),
        duration_ms=round(1000 * (time.perf_counter() - t0), 2),
        error=error,
    )
