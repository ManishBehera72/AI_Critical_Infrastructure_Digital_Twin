"""Run the multi-agent workflow on four live transformer scenarios and save full traces.

Run:  .venv/Scripts/python scripts/demo_agents.py   (Windows)
      .venv/bin/python scripts/demo_agents.py       (Linux/macOS)

Traces are written to docs/agent_traces/*.json. Uses the existing Engine,
simulator, twin, forecast, what-if and planner code without changing any of it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin.agents import TransformerAgentOrchestrator  # noqa: E402
from twin.agents.state import jsonable  # noqa: E402
from twin.engine import Engine  # noqa: E402

OUT = ROOT / "docs" / "agent_traces"


def tick_until(engine: Engine, predicate, max_days: float = 15.0) -> bool:
    limit = int(max_days * 96)
    for _ in range(limit):
        if not engine.tick():
            return False
        if predicate():
            return True
    return False


def summary(name: str, state: dict) -> str:
    d = state.get("diagnosis_result") or {}
    m = state.get("maintenance_result") or {}
    return (f"{name}: workflow={state['workflow_status']} agents={state['agent_status']} "
            f"fault={d.get('fault_type')} action={m.get('recommended_action')} "
            f"review={m.get('review_status')} ms={state['orchestration_ms']}")


def save(name: str, state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(jsonable(state), indent=1))
    print(summary(name, state))


def run_orch(orch, engine: Engine) -> dict:
    return orch.run(engine.twin, history=[dict(d=r["d"], h=r["h"]) for r in engine.history[-200:]],
                    days_since_service=engine.days_since_service(), phase_data=engine.phase_state())


def main() -> None:
    orch = TransformerAgentOrchestrator()

    # Scenario A: cooling degradation (progressive cooling loss at low load)
    e = Engine(db=":memory:")
    e.reset("cooling_low_load", 42)
    tick_until(e, lambda: e.twin.alert is not None and e.twin.alert["component"] == "cooling")
    save("scenario_a_cooling_degradation", run_orch(orch, e))

    # Scenario B: severe phase imbalance on phase B (injected at day 2 by the scenario)
    e = Engine(db=":memory:")
    e.reset("phase_imbalance_severe", 42)
    tick_until(e, lambda: e.day > 2.2, max_days=5.0)
    save("scenario_b_phase_imbalance", run_orch(orch, e))

    # Scenario C: sensor failure (stuck winding temperature and missing hydrogen)
    e = Engine(db=":memory:")
    e.reset("sensor_stuck", 42)
    tick_until(e, lambda: any(v["status"] != "ok" for v in e.twin.sensor_state.values()))
    save("scenario_c_sensor_failure", run_orch(orch, e))

    # Scenario D: balanced overload
    e = Engine(db=":memory:")
    e.reset("normal", 42)
    e.inject("conditions", load_mult=1.55)
    tick_until(e, lambda: e.twin.last_ctx[0] >= 1.0, max_days=2.0)
    save("scenario_d_overload", run_orch(orch, e))

    print("traces in", OUT)


if __name__ == "__main__":
    main()
