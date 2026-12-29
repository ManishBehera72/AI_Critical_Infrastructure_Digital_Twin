"""Multi-agent layer: independent agents, routing, evidence and API integration."""
import ast
import inspect
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from twin.agents import (TransformerAgentOrchestrator, TransformerDiagnosisAgent,
                         TransformerMaintenanceAgent, TransformerPredictionAgent,
                         TransformerSimulationAgent)
from twin.agents import diagnosis as m_diag
from twin.agents import llm as m_llm
from twin.agents import maintenance as m_maint
from twin.agents import orchestrator as m_orch
from twin.agents import prediction as m_pred
from twin.agents import service as m_service
from twin.agents import simulation as m_sim
from twin.agents import state as m_state
from twin.agents.llm import OllamaNarrator
from twin.asset import COMPONENTS
from twin.engine import Engine
from twin.pipeline import Model, Twin
from twin.plant import Plant, run
from twin.server import create_app
from twin.whatif import Scenario, simulate

MODEL = Model()


def make_twin(seed):
    p = Plant(seed)
    return p, Twin(MODEL).commission(run(p, 21))


def advance(p, tw, days):
    for rd in run(p, days):
        tw.step(rd)


def snapshot_twin(tw):
    return (tw.x.copy(), tw.P.copy(), tw.profile.copy(), tw.last_ctx.copy(), tw.nominal.top, tw.t_h)


def same_twin(tw, before):
    return all(np.array_equal(a, b) for a, b in zip(before, snapshot_twin(tw)))


@pytest.fixture(scope="module")
def healthy():
    p, tw = make_twin(8101)
    advance(p, tw, 1)
    return p, tw


@pytest.fixture(scope="module")
def cooling():
    p, tw = make_twin(8102)
    p.load_mult = .6
    advance(p, tw, 2)
    p.damage("cooling", .4)
    advance(p, tw, 1)
    assert tw.alert is not None and tw.alert["component"] == "cooling"
    return p, tw


@pytest.fixture(scope="module")
def sensor_fault():
    p, tw = make_twin(8103)
    advance(p, tw, 2)
    p.fault_sensor("winding_temp", "stuck", 15)
    advance(p, tw, 5)
    assert tw.sensor_state["winding_temp"]["status"] == "stuck" and tw.alert is None
    return p, tw


@pytest.fixture(scope="module")
def overload():
    p, tw = make_twin(8104)
    advance(p, tw, 1)
    p.load_mult, p.ambient_offset = 1.6, 2.0
    for rd in run(p, 2):
        tw.step(rd)
        if tw.last_ctx[0] >= 1.0:
            break
    assert tw.last_ctx[0] >= 1.0
    return p, tw


# ---- independent agents ----------------------------------------------------------
def test_each_agent_runs_independently(cooling):
    _p, tw = cooling
    before = snapshot_twin(tw)

    diag = TransformerDiagnosisAgent().run(tw)
    assert diag["agent"] == "diagnosis" and diag["status"] == "completed"
    assert diag["fault_detected"] is True and diag["fault_type"] == "Cooling degradation"
    assert diag["affected_component"] == "cooling" and diag["evidence"]
    assert diag["sensor_reliability"] and diag["severity"] in ("moderate", "high", "critical")
    assert 0 <= diag["confidence"] <= 1 and diag["limitations"]

    pred = TransformerPredictionAgent().run(tw, diagnosis=diag)
    assert pred["agent"] == "prediction" and pred["status"] == "completed"
    assert set(pred["failure_risk"]) >= {"7d", "14d", "30d", "by_component_30d"}
    assert isinstance(pred["rul_estimate"], float) and len(pred["rul_range"]) == 2
    assert pred["rul_range"][0] <= pred["rul_estimate"] <= pred["rul_range"][1]
    assert pred["degradation_trend"]["cooling"]["degrading"] is True
    assert pred["contributing_factors"] and pred["model_version"] and pred["limitations"]

    sim = TransformerSimulationAgent().run(tw, diagnosis=diag)
    assert sim["agent"] == "simulation" and sim["status"] == "completed"
    assert sim["baseline_results"]["p_fail"] >= 0 and len(sim["alternative_results"]) >= 4
    assert sim["comparison"]["target_component"] == "cooling"
    assert sim["comparison"]["phase_imbalance_supported"] is True
    assert sim["execution_time_ms"] > 0 and sim["limitations"]
    assert same_twin(tw, before), "what-if simulation must not change the live twin"

    maint = TransformerMaintenanceAgent().run(tw, diagnosis=diag, prediction=pred, simulation=sim)
    assert maint["agent"] == "maintenance" and maint["status"] == "completed"
    assert maint["recommended_action"] == "Schedule maintenance"
    assert maint["priority"] in ("low", "medium", "high")
    assert maint["review_status"] == "pending" and maint["approval_required"] is True
    assert maint["executed"] is False
    assert maint["reasoning"] and maint["diagnostic_evidence"] and maint["prediction_evidence"]
    assert maint["simulation_evidence"] and maint["expected_benefit"]
    assert same_twin(tw, before), "maintenance planning must not change the live twin"


def test_simulation_request_and_bad_input(cooling):
    _p, tw = cooling
    ok = TransformerSimulationAgent().run(tw, request=[dict(name="Lower load", load_mult=.7),
                                                      dict(name="Repair cooling", maintain="cooling",
                                                           maintain_day=1)])
    assert ok["status"] == "completed" and len(ok["alternative_results"]) == 2
    assert ok["alternative_results"][0]["name"] == "Lower load"

    bad = TransformerSimulationAgent().run(tw, request=[dict(load_mult=99)])
    assert bad["status"] == "failed" and bad["alternative_results"] == [] and bad["comparison"] == {}
    assert bad["limitations"] and bad["limitations"][0].startswith("Simulation failed")


def test_optional_llm_fallback_does_not_break(cooling):
    _p, tw = cooling
    dead = OllamaNarrator(url="http://127.0.0.1:9", timeout=0.2)
    out = TransformerDiagnosisAgent().run(tw, narrator=dead)
    assert out["status"] == "completed" and out["fault_type"] == "Cooling degradation"
    assert "explanation" not in out
    assert any("Local LLM explanation unavailable" in s for s in out["limitations"])


# ---- orchestration and conditional routing ---------------------------------------
def test_normal_operation_skips_unneeded_agents(healthy):
    _p, tw = healthy
    before = snapshot_twin(tw)
    state = TransformerAgentOrchestrator().run(tw)
    assert state["agent_status"] == dict(diagnosis="completed", prediction="pending",
                                         simulation="pending", maintenance="pending")
    assert state["workflow_status"] == "completed_normal"
    assert state["final_decision"]["recommended_action"] == "Continue monitoring"
    assert state["final_decision"]["awaiting_engineer_review"] is False
    assert [e["agent"] for e in state["execution_log"]] == ["diagnosis", "orchestrator"]
    assert state["prediction_result"] is None and state["simulation_results"] is None
    for key in ("run_id", "asset_id", "timestamp", "telemetry", "twin_state", "diagnosis_result",
                "agent_status", "execution_log", "errors", "workflow_status", "routing",
                "orchestration_ms", "orchestration_overhead_ms"):
        assert key in state
    assert same_twin(tw, before)


def test_cooling_degradation_full_collaboration(cooling):
    _p, tw = cooling
    before = snapshot_twin(tw)
    state = TransformerAgentOrchestrator().run(tw)
    assert state["agent_status"] == dict(diagnosis="completed", prediction="completed",
                                         simulation="completed", maintenance="completed")
    assert state["workflow_status"] == "completed"
    assert state["diagnosis_result"]["fault_type"] == "Cooling degradation"
    assert state["diagnosis_result"]["affected_component"] == "cooling"
    assert state["prediction_result"]["failure_risk"]["30d"] >= 0
    assert state["simulation_results"]["comparison"]["alternatives"]
    maint = state["maintenance_result"]
    assert maint["review_status"] == "pending" and maint["recommended_action"]
    assert maint["assessment"]["evidence_class"] in ("confirmed_fault", "suspected_fault",
                                                     "predicted_future_risk")
    order = [e["agent"] for e in state["execution_log"]]
    assert order == ["diagnosis", "prediction", "simulation", "maintenance", "orchestrator"]
    assert all(e["duration_ms"] >= 0 for e in state["execution_log"])
    assert len(state["routing"]) == 4 and "normal operation" not in " ".join(state["routing"])
    assert state["errors"] == [] and state["orchestration_ms"] > 0
    assert same_twin(tw, before), "agent workflow must not change the live twin or forecast RNG"


def test_sensor_failure_is_data_quality_not_asset_fault(sensor_fault):
    _p, tw = sensor_fault
    state = TransformerAgentOrchestrator().run(tw)
    diag = state["diagnosis_result"]
    assert diag["category"] == "sensor" and diag["fault_type"] == "Frozen sensor"
    assert diag["affected_component"] is None
    assert any(f["sensor"] == "winding_temp" for f in diag["sensor_faults"])
    assert diag["sensor_reliability"]["winding_temp"]["reliable"] is False
    assert state["agent_status"]["prediction"] == "completed"
    assert state["agent_status"]["simulation"] == "completed"
    assert state["agent_status"]["maintenance"] == "completed"
    assert state["prediction_result"]["confidence"] < 1
    assert state["maintenance_result"]["recommended_action"] == "Investigate sensor"
    assert state["workflow_status"] == "completed"


def test_overload_is_operational_and_all_agents_collaborate(overload):
    _p, tw = overload
    state = TransformerAgentOrchestrator().run(tw)
    diag = state["diagnosis_result"]
    assert diag["fault_type"] == "Overload" and diag["category"] == "operational"
    assert diag["fault_detected"] is True and diag["affected_component"] is None
    assert state["agent_status"] == dict(diagnosis="completed", prediction="completed",
                                         simulation="completed", maintenance="completed")
    names = [a["name"] for a in state["simulation_results"]["alternative_results"]]
    assert any("Reduce load" in n for n in names)
    assert state["maintenance_result"]["recommended_action"] == "Reduce transformer loading"
    assert state["maintenance_result"]["review_status"] == "pending"
    assert state["workflow_status"] == "completed"


def test_failed_simulation_gives_partial_result_without_fabricated_comparison(cooling):
    _p, tw = cooling
    before = snapshot_twin(tw)
    state = TransformerAgentOrchestrator().run(tw, what_if=[dict(name="bad", load_mult=99)])
    assert state["agent_status"]["diagnosis"] == "completed"
    assert state["agent_status"]["simulation"] == "failed"
    assert state["simulation_results"]["status"] == "failed"
    assert state["simulation_results"]["comparison"] == {}
    assert state["simulation_results"]["alternative_results"] == []
    assert state["agent_status"]["maintenance"] == "completed"
    assert state["workflow_status"] == "completed_partial"
    assert state["errors"] and "Simulation failed" in state["errors"][0]
    assert state["final_decision"]["partial"] is True
    assert "simulation" not in state["final_decision"]["agents_used"]
    assert same_twin(tw, before)


def test_exception_in_agent_is_contained(overload):
    class BrokenDiagnosis:
        def run(self, *args, **kwargs):
            raise RuntimeError("diagnosis offline")

    state = TransformerAgentOrchestrator(diagnosis_agent=BrokenDiagnosis()).run(overload[1])
    assert state["agent_status"]["diagnosis"] == "failed"
    assert state["agent_status"]["prediction"] == "pending"
    assert state["workflow_status"] == "failed"
    assert any("diagnosis offline" in e for e in state["errors"])
    assert state["final_decision"]["recommended_action"] is None


def test_invalid_agent_output_fails_validation(overload):
    class NotAnObject:
        def run(self, *args, **kwargs):
            return ["not", "a", "dict"]

    state = TransformerAgentOrchestrator(prediction_agent=NotAnObject()).run(overload[1])
    assert state["agent_status"]["prediction"] == "failed"
    assert state["prediction_result"] is None
    assert state["workflow_status"] == "completed_partial"
    assert state["agent_status"]["simulation"] == "pending"     # failed prediction -> skip simulation
    assert state["agent_status"]["maintenance"] == "completed"
    assert state["maintenance_result"]["assessment"]["predicted_future_risk"] is False
    assert any("ValidationError" in e for e in state["errors"])


def test_custom_what_if_reaches_simulation_agent(cooling):
    _p, tw = cooling
    state = TransformerAgentOrchestrator().run(tw, what_if=[dict(name="Only repair", maintain="cooling",
                                                                 maintain_day=1)])
    alts = state["simulation_results"]["alternative_results"]
    assert [a["name"] for a in alts] == ["Only repair"]
    assert state["simulation_results"]["comparison"]["best_by_failure_risk"] == "Only repair"


# ---- safety and separation --------------------------------------------------------
def test_agents_do_not_import_simulator_or_read_truth():
    for mod in (m_diag, m_pred, m_sim, m_maint, m_orch, m_state, m_service, m_llm):
        tree = ast.parse(inspect.getsource(mod))
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not {"plant", "Plant", "engine", "Engine"} & (names | mods), mod.__name__
        assert "truth" not in attrs and "source" not in attrs, mod.__name__


def test_agents_never_use_future_failure_times_in_forecast():
    """Changing only the simulator truth must not change an agent result for the same twin."""
    p, tw = make_twin(8105)
    p.load_mult = .6
    advance(p, tw, 2)
    p.damage("cooling", .3)
    advance(p, tw, 3)
    first = TransformerPredictionAgent().run(tw)
    p.d = np.zeros(5)                 # clear hidden truth only; the twin belief is unchanged
    p.fail_t, p.failed = None, None
    second = TransformerPredictionAgent().run(tw)
    assert first["failure_risk"] == second["failure_risk"]
    assert first["rul_estimate"] == second["rul_estimate"]
    assert first["rul_range"] == second["rul_range"]


# ---- phase imbalance -------------------------------------------------------------
def test_balanced_plant_and_imbalance_model():
    from twin.plant import Plant
    p = Plant(42)
    rd = p.step()
    ph = p.phase_reading()
    assert ph["imbalance_pct"] == 0 and ph["affected_phase"] is None and ph["severity"] == "none"
    assert len(ph["currents_a"]) == 3 and abs(ph["negative_sequence_pct"]) < 1e-6
    assert p.phase_factors == [1.0, 1.0, 1.0]

    p.set_phase_imbalance("B", "severe")
    ph = p.phase_reading()
    assert ph["affected_phase"] == "B" and ph["imbalance_pct"] > 15 and ph["negative_sequence_pct"] > 5
    assert ph["currents_a"][1] == max(ph["currents_a"])
    p.set_phase_imbalance(severity="clear")
    assert p.phase_reading()["imbalance_pct"] == 0
    with pytest.raises(ValueError):
        p.set_phase_imbalance("D", "moderate")
    with pytest.raises(ValueError):
        p.set_phase_imbalance("B", "huge")
    assert rd.t_h > 0


def test_phase_imbalance_scenario_end_to_end():
    e = Engine(db=":memory:")
    e.reset("phase_imbalance_severe", 42)
    for _ in range(240):                 # scenario injects the imbalance on day 2
        assert e.tick()
    ph = e.phase_state()
    assert ph["affected_phase"] == "B" and ph["imbalance_pct"] > 30 and ph["severity"] == "critical"
    state = TransformerAgentOrchestrator().run(e.twin, phase_data=ph)
    diag = state["diagnosis_result"]
    assert diag["category"] == "phase_imbalance" and diag["fault_type"] == "Phase imbalance"
    assert diag["affected_phase"] == "B" and diag["affected_component"] == "winding"
    assert diag["severity"] == "critical" and diag["fault_detected"] is True
    assert any("unbalance" in e.lower() for e in diag["evidence"])
    assert state["agent_status"] == dict(diagnosis="completed", prediction="completed",
                                         simulation="completed", maintenance="completed")
    assert state["workflow_status"] == "completed"
    names = [a["name"] for a in state["simulation_results"]["alternative_results"]]
    assert "Rebalance phase distribution" in names
    assert state["simulation_results"]["comparison"]["phase_rebalance_supported"] is True
    assert state["simulation_results"]["baseline_results"]["parameters"]["phase_factors"] == ph["factors"]
    assert state["maintenance_result"]["recommended_action"] == "Investigate phase imbalance"
    assert state["maintenance_result"]["review_status"] == "pending"
    assert state["maintenance_result"]["executed"] is False
    assert state["maintenance_result"]["assessment"]["evidence_class"] == "confirmed_fault"
    e.flush()


def test_whatif_phase_factors_are_ordered_and_leave_twin_untouched(cooling):
    _p, tw = cooling
    before = snapshot_twin(tw)
    imb = simulate(tw, Scenario(name="imbalanced", horizon_days=10, phase_factors=[.8, 1.4, .8]), n=120)
    bal = simulate(tw, Scenario(name="balanced", horizon_days=10, phase_factors=[1.0, 1.0, 1.0]), n=120)
    plain = simulate(tw, Scenario(name="plain", horizon_days=10), n=120)
    assert imb["peak_hotspot"] >= bal["peak_hotspot"]
    assert imb["p_fail"] >= bal["p_fail"]
    assert bal["peak_hotspot"] == pytest.approx(plain["peak_hotspot"])
    assert bal["p_fail"] == pytest.approx(plain["p_fail"])
    assert same_twin(tw, before)
    for bad in (dict(phase_factors=[1, 1]), dict(phase_factors=[1, 1, 5]), dict(phase_factors=[1, 1, "x"])):
        with pytest.raises(ValueError):
            Scenario(**bad).validate()


def test_workflow_preserves_existing_forecast_and_measures_overhead(cooling):
    _p, tw = cooling
    before = tw.forecast(horizons=(7, 14, 30), n=200)
    state = TransformerAgentOrchestrator().run(tw)
    after = tw.forecast(horizons=(7, 14, 30), n=200)
    assert before == after, "agent workflow must not change the existing twin forecast"
    assert state["orchestration_ms"] >= state["orchestration_overhead_ms"] >= 0
    for entry in state["execution_log"]:
        assert entry["duration_ms"] >= 0
        if entry["agent"] in ("diagnosis", "prediction", "simulation", "maintenance"):
            assert entry["inputs"] and entry["task"]


def test_whatif_engine_still_works_on_twin(cooling):
    _p, tw = cooling
    before = snapshot_twin(tw)
    r = simulate(tw, Scenario(name="x", horizon_days=10, load_mult=.7), n=60)
    assert r["p_fail"] >= 0 and same_twin(tw, before)


# ---- HTTP integration ------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(":memory:")) as c:
        yield c


def test_http_agent_endpoints_and_existing_routes(client):
    assert client.get("/api/agents/status").json()["workflow_status"] == "idle"
    s = client.post("/api/control", json=dict(action="reset", scenario="normal", seed=42)).json()
    assert s["scenario"] == "normal"
    r = client.post("/api/agents/run", json={})
    assert r.status_code == 200
    state = r.json()
    assert state["workflow_status"] == "completed_normal"
    assert state["agent_status"]["diagnosis"] == "completed"
    assert state["run_id"] and state["execution_log"]
    assert client.get("/api/agents/status").json()["run_id"] == state["run_id"]
    runs = client.get("/api/agents/history").json()["runs"]
    assert runs and runs[0]["run_id"] == state["run_id"]
    # existing routes remain available
    assert client.get("/api/meta").status_code == 200
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/whatif", json=dict(scenarios=[dict(name="x")])).status_code == 200
    # invalid what-if list length is rejected by request validation
    assert client.post("/api/agents/run", json=dict(what_if=[dict()] * 9)).status_code == 422


def test_agent_service_reports_live_while_simulation_runs():
    from twin.agents.service import AgentService
    e = Engine(db=":memory:")
    e.reset("normal", 42)
    svc = AgentService(e, auto_interval_s=0.0, day_bucket_days=2.0)
    assert svc.latest() is None and svc.maybe_auto_run() is None      # paused: no auto run

    e.control("start")
    first = svc.maybe_auto_run()
    assert first is not None and first["run_mode"] == "live"
    assert first["trigger"].startswith("Live:") and first["engine_version"] == e.version
    assert first["asset_day"] >= 0 and first["workflow_status"] == "completed_normal"
    assert svc.maybe_auto_run() is None                                # same live state: no duplicate

    # a sensor status change triggers a new live report
    e.inject("sensor", sensor="h2", mode="stuck")
    for _ in range(40):
        e.tick()
    second = svc.maybe_auto_run()
    assert second is not None and second["run_id"] != first["run_id"]
    assert second["diagnosis_result"]["category"] == "sensor"
    assert "sensor h2 stuck" in second["trigger"]

    # crossing the asset-day bucket triggers a scheduled live refresh
    target = (int(e.day // 2.0) + 1) * 2.0
    while e.day < target + 0.1:
        e.tick()
    third = svc.maybe_auto_run()
    assert third is not None and third["run_id"] != second["run_id"]

    # pausing the simulation stops automatic reports
    e.control("pause")
    e.inject("conditions", load_mult=1.5)
    for _ in range(4):
        e.tick()
    assert svc.maybe_auto_run() is None

    pts = svc.trend()
    assert len(pts) == 3 and [p["run_id"] for p in pts] == [first["run_id"], second["run_id"], third["run_id"]]
    need = {"run_id", "asset_day", "engine_version", "run_mode", "trigger", "fault_type", "category",
            "risk_30d", "rul_median", "anomaly_score", "weakest_health", "recommended_action", "priority"}
    assert all(need <= set(p) for p in pts)
    assert [p["asset_day"] for p in pts] == sorted(p["asset_day"] for p in pts)


def test_http_live_agent_reports_and_trend(client):
    client.post("/api/control", json=dict(action="reset", scenario="normal", seed=42))
    manual = client.post("/api/agents/run", json={}).json()
    assert manual["run_mode"] == "manual" and manual["trigger"].startswith("Manual")
    pts = client.get("/api/agents/trend").json()["points"]
    assert pts and pts[-1]["run_id"] == manual["run_id"]

    client.post("/api/control", json=dict(action="speed", speed=48))
    client.post("/api/control", json=dict(action="start"))
    live = None
    for _ in range(40):
        time.sleep(0.25)
        st = client.get("/api/agents/status").json()
        if st.get("run_mode") == "live":
            live = st
            break
    client.post("/api/control", json=dict(action="pause"))
    assert live is not None, "agents did not report live while the simulation was running"
    assert live["trigger"].startswith("Live:") and live["run_id"] != manual["run_id"]
    assert live["workflow_status"] in ("completed", "completed_normal", "completed_partial")
    pts = client.get("/api/agents/trend").json()["points"]
    assert len(pts) >= 2 and pts[-1]["run_mode"] == "live"
    assert any(p["engine_version"] == live["engine_version"] for p in pts)
    assert all("asset_day" in p and "trigger" in p for p in pts)

    client.post("/api/control", json=dict(action="reset", scenario="normal", seed=42))
    client.post("/api/agents/run", json={})


def test_http_phase_imbalance_injection_and_agents(client):
    client.post("/api/control", json=dict(action="reset", scenario="normal", seed=7))
    r = client.post("/api/inject", json=dict(kind="imbalance", args=dict(phase="C", severity="severe")))
    assert r.status_code == 200 and r.json() == {"ok": True}
    for _ in range(8):
        client.post("/api/control", json=dict(action="step"))
    state = client.post("/api/agents/run", json={}).json()
    diag = state["diagnosis_result"]
    assert diag["fault_type"] == "Phase imbalance" and diag["affected_phase"] == "C"
    assert state["workflow_status"] == "completed"
    assert state["maintenance_result"]["recommended_action"] == "Investigate phase imbalance"
    assert client.post("/api/inject", json=dict(kind="imbalance", args=dict(phase="Z"))).status_code == 422
    client.post("/api/control", json=dict(action="reset", scenario="normal", seed=42))
