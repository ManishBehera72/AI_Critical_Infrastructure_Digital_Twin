"""LangGraph orchestrator for the four specialist agents.

Workflow:
    START -> diagnosis
    diagnosis --(normal or failed)--> finalize
    diagnosis --(physical / sensor / operational)--> prediction
    prediction --(completed)--> simulation
    prediction --(failed)--> maintenance
    simulation -> maintenance -> finalize -> END

Each agent runs only when its input is needed and valid. A failed agent does not
stop the workflow: its result is kept as failed, the error is recorded, and the
remaining agents continue with the evidence that is available.
"""
from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone

from langgraph.graph import END, START, StateGraph

from .diagnosis import TransformerDiagnosisAgent
from .llm import OllamaNarrator
from .maintenance import TransformerMaintenanceAgent
from .prediction import TransformerPredictionAgent
from .simulation import TransformerSimulationAgent
from .state import (AGENT_ORDER, AgentState, DiagnosisOutput, MaintenanceOutput,
                    PredictionOutput, SimulationOutput, jsonable, log_entry,
                    telemetry_from_twin, twin_state_summary)


class TransformerAgentOrchestrator:
    """Coordinates the four agents through a LangGraph state graph."""

    def __init__(self, diagnosis_agent=None, prediction_agent=None, simulation_agent=None,
                 maintenance_agent=None, simulation_samples: int = 200, simulation_horizon_days: float = 30.0):
        self.diagnosis_agent = diagnosis_agent or TransformerDiagnosisAgent()
        self.prediction_agent = prediction_agent or TransformerPredictionAgent()
        self.simulation_agent = simulation_agent or TransformerSimulationAgent()
        self.maintenance_agent = maintenance_agent or TransformerMaintenanceAgent()
        self.simulation_samples = simulation_samples
        self.simulation_horizon_days = simulation_horizon_days
        self._lock = threading.Lock()
        self._active: dict | None = None
        self.graph = self._build()

    # ---- graph ------------------------------------------------------------
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("diagnosis", self._diagnosis_node)
        g.add_node("prediction", self._prediction_node)
        g.add_node("simulation", self._simulation_node)
        g.add_node("maintenance", self._maintenance_node)
        g.add_node("finalize", self._finalize_node)
        g.add_edge(START, "diagnosis")
        g.add_conditional_edges("diagnosis", self._route_after_diagnosis,
                                {"continue": "prediction", "finish": "finalize"})
        g.add_conditional_edges("prediction", self._route_after_prediction,
                                {"simulate": "simulation", "skip": "maintenance"})
        g.add_edge("simulation", "maintenance")
        g.add_edge("maintenance", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # ---- public API -------------------------------------------------------
    def run(self, twin, *, history: list | None = None, days_since_service: float | None = None,
            what_if: list[dict] | None = None, phase_data: dict | None = None, use_llm: bool = False,
            run_id: str | None = None, asset_id: str = "transformer-5mva-33-11kv", narrator=None) -> dict:
        """Run the workflow on the current twin state. Does not modify the twin or the asset."""
        with self._lock:
            run_id = run_id or uuid.uuid4().hex[:12]
            if narrator is None and use_llm:
                narrator = OllamaNarrator()
            state: AgentState = dict(
                run_id=run_id,
                asset_id=asset_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                telemetry=telemetry_from_twin(twin, phase_data),
                twin_state=twin_state_summary(twin),
                diagnosis_result=None, prediction_result=None, simulation_results=None,
                maintenance_result=None,
                agent_status={name: "pending" for name in AGENT_ORDER},
                execution_log=[], errors=[], routing=[],
                workflow_status="running", final_decision=None,
            )
            self._active = dict(twin=twin, history=list(history or []),
                                days_since_service=days_since_service, what_if=what_if,
                                phase_data=phase_data, narrator=narrator)
            t0 = time.perf_counter()
            try:
                out = self.graph.invoke(state)
            finally:
                self._active = None
            total_ms = round(1000 * (time.perf_counter() - t0), 2)
            agent_ms = sum(e.get("duration_ms", 0.0) for e in out.get("execution_log", [])
                           if e.get("agent") in AGENT_ORDER)
            out["orchestration_ms"] = total_ms
            out["orchestration_overhead_ms"] = round(max(0.0, total_ms - agent_ms), 2)
            return jsonable(out)

    # ---- helpers ----------------------------------------------------------
    def _refs(self, state, *names) -> dict:
        return dict(run_id=state["run_id"], t_h=state["telemetry"]["t_h"], references=list(names))

    def _invoke(self, name, task, schema, state, refs, call):
        t0 = time.perf_counter()
        try:
            raw = call()
            result = schema.model_validate(jsonable(raw)).model_dump()
            if result.get("status") != "completed":
                err = "; ".join(result.get("limitations") or ["agent reported failure"])
                return result, "failed", log_entry(name, task, "failed", t0, refs, output=result, error=err)
            return result, "completed", log_entry(name, task, "completed", t0, refs, output=result)
        except Exception as e:                                    # noqa: BLE001 - keep workflow alive
            err = f"{type(e).__name__}: {e}"
            return None, "failed", log_entry(name, task, "failed", t0, refs, output=None, error=err)

    def _next_routing(self, state, next_step: str, why: str) -> dict:
        return dict(routing=[f"{why} -> {next_step}"])

    # ---- nodes ------------------------------------------------------------
    def _diagnosis_node(self, state):
        ctx = self._active
        task = "Diagnose the current transformer condition"
        refs = self._refs(state, "telemetry", "twin_state", "phases")
        result, status, entry = self._invoke(
            "diagnosis", task, DiagnosisOutput, state, refs,
            lambda: self.diagnosis_agent.run(ctx["twin"], phase_data=ctx["phase_data"], narrator=ctx["narrator"]))
        category = (result or {}).get("category", "unknown")
        if status != "completed":
            route = self._next_routing(state, "finalize", f"diagnosis {status}")
        elif category == "none":
            route = self._next_routing(state, "finalize", "normal operation")
        else:
            route = self._next_routing(state, "prediction", f"{category} abnormality")
        return dict(
            diagnosis_result=result if status == "completed" else result,
            agent_status={**state["agent_status"], "diagnosis": status},
            execution_log=[entry],
            errors=[entry["error"]] if entry["error"] else [],
            **route,
        )

    def _route_after_diagnosis(self, state) -> str:
        if state["agent_status"].get("diagnosis") != "completed":
            return "finish"
        category = (state.get("diagnosis_result") or {}).get("category", "none")
        return "finish" if category == "none" else "continue"

    def _prediction_node(self, state):
        ctx = self._active
        task = "Predict failure risk and remaining useful life"
        refs = self._refs(state, "twin_state", "diagnosis_result")
        result, status, entry = self._invoke(
            "prediction", task, PredictionOutput, state, refs,
            lambda: self.prediction_agent.run(ctx["twin"], diagnosis=state.get("diagnosis_result"),
                                              narrator=ctx["narrator"]))
        route = self._next_routing(state, "simulation" if status == "completed" else "maintenance",
                                   "prediction " + ("completed" if status == "completed" else "failed"))
        return dict(
            prediction_result=result,
            agent_status={**state["agent_status"], "prediction": status},
            execution_log=[entry],
            errors=[entry["error"]] if entry["error"] else [],
            **route,
        )

    def _route_after_prediction(self, state) -> str:
        # A failed prediction never becomes a zero-risk prediction: mark it failed and skip simulation.
        return "simulate" if state["agent_status"].get("prediction") == "completed" else "skip"

    def _simulation_node(self, state):
        ctx = self._active
        task = "Run what-if simulation and compare alternatives"
        refs = self._refs(state, "twin_state", "diagnosis_result", "prediction_result")
        request = {"scenarios": ctx["what_if"]} if ctx["what_if"] else None
        result, status, entry = self._invoke(
            "simulation", task, SimulationOutput, state, refs,
            lambda: self.simulation_agent.run(
                ctx["twin"], request=request, diagnosis=state.get("diagnosis_result"),
                phase_data=ctx["phase_data"],
                horizon_days=self.simulation_horizon_days, samples=self.simulation_samples,
                scenario_id=f"whatif-{state['run_id']}", narrator=ctx["narrator"]))
        route = self._next_routing(state, "maintenance", "simulation " + status)
        return dict(
            simulation_results=result,
            agent_status={**state["agent_status"], "simulation": status},
            execution_log=[entry],
            errors=[entry["error"]] if entry["error"] else [],
            **route,
        )

    def _maintenance_node(self, state):
        ctx = self._active
        task = "Recommend a maintenance or operational action"
        refs = self._refs(state, "twin_state", "diagnosis_result", "prediction_result", "simulation_results")
        result, status, entry = self._invoke(
            "maintenance", task, MaintenanceOutput, state, refs,
            lambda: self.maintenance_agent.run(
                ctx["twin"], diagnosis=state.get("diagnosis_result"),
                prediction=state.get("prediction_result"),
                simulation=state.get("simulation_results"),
                days_since_service=ctx["days_since_service"], narrator=ctx["narrator"]))
        route = self._next_routing(state, "finalize", "maintenance " + status)
        return dict(
            maintenance_result=result if status == "completed" else result,
            agent_status={**state["agent_status"], "maintenance": status},
            execution_log=[entry],
            errors=[entry["error"]] if entry["error"] else [],
            **route,
        )

    def _finalize_node(self, state):
        t0 = time.perf_counter()
        statuses = state["agent_status"]
        diagnosis = state.get("diagnosis_result") or {}
        maintenance = state.get("maintenance_result")
        errors = list(state.get("errors") or [])
        if errors:
            workflow = "completed_partial" if any(v == "completed" for v in statuses.values()) else "failed"
        elif statuses.get("maintenance") == "completed":
            workflow = "completed"
        elif statuses.get("diagnosis") == "completed" and diagnosis.get("category") == "none":
            workflow = "completed_normal"
        else:
            workflow = "failed"

        if statuses.get("maintenance") == "completed" and maintenance:
            decision = dict(
                partial=(workflow == "completed_partial"),
                errors=errors,
                recommended_action=maintenance.get("recommended_action"),
                priority=maintenance.get("priority"),
                title=maintenance.get("title"),
                component=maintenance.get("component"),
                review_status=maintenance.get("review_status", "pending"),
                evidence_class=(maintenance.get("assessment") or {}).get("evidence_class"),
                reasoning=list(maintenance.get("reasoning", [])),
                expected_benefit=maintenance.get("expected_benefit"),
                awaiting_engineer_review=True,
                agents_used=[k for k in AGENT_ORDER if statuses.get(k) == "completed"],
            )
        elif workflow == "completed_normal":
            decision = dict(
                recommended_action="Continue monitoring", priority="none", review_status="not_required",
                evidence_class="normal", title="Continue normal operation",
                reasoning=["Diagnosis found no physical, sensor or operational abnormality; prediction, "
                           "simulation and maintenance agents were not needed."],
                awaiting_engineer_review=False, agents_used=["diagnosis"],
            )
        else:
            decision = dict(
                recommended_action=None, priority="unknown", review_status="pending",
                reasoning=errors or ["No agent produced a usable result."],
                awaiting_engineer_review=False, partial=True,
                agents_used=[k for k in AGENT_ORDER if statuses.get(k) == "completed"],
            )
        entry = log_entry("orchestrator", "Route agents and assemble final engineering decision", workflow,
                          t0, dict(run_id=state["run_id"], agent_status=dict(statuses)),
                          output=dict(workflow_status=workflow, final_decision=decision))
        return dict(
            workflow_status=workflow,
            final_decision=decision,
            execution_log=[entry],
        )
