"""Simulation Agent: runs what-if alternatives with the existing what-if engine."""
from __future__ import annotations

import time
from dataclasses import asdict

from ..whatif import Scenario, simulate
from .llm import add_explanation
from .state import SimulationOutput, jsonable


def _summary(sc: Scenario, r: dict) -> dict:
    return dict(
        name=sc.name,
        parameters=jsonable(asdict(sc)),
        p_fail=round(float(r["p_fail"]), 4),
        rul_days=dict(p10=round(float(r["rul"][0]), 1), p50=round(float(r["rul"][1]), 1),
                      p90=round(float(r["rul"][2]), 1)),
        end_health={c: round(float(v), 2) for c, v in r["end_health"].items()},
        weakest_component=r["weakest"],
        peak_hotspot_c=round(float(r["peak_hotspot"]), 2),
        equivalent_ageing_days=round(float(r["ageing_days"]), 2),
    )


def default_scenarios(diagnosis: dict | None, horizon_days: float, phase_data: dict | None = None) -> list[dict]:
    """Alternatives based on the diagnosis. Any other Scenario field can be requested instead."""
    category = (diagnosis or {}).get("category")
    if category == "phase_imbalance":
        out = [
            dict(name="Rebalance phase distribution", phase_factors=[1.0, 1.0, 1.0]),
            dict(name="Rebalance and reduce load to 85%", load_mult=.85, phase_factors=[1.0, 1.0, 1.0]),
            dict(name="Reduce load to 70% (imbalance unchanged)", load_mult=.70),
            dict(name="Increase load by 25% (imbalance unchanged)", load_mult=1.25),
            dict(name="Ambient temperature +5 C", ambient_offset=5.0),
        ]
        for s in out:
            s["horizon_days"] = horizon_days
        return out
    target = (diagnosis or {}).get("affected_component") if category == "physical" else None
    out = [
        dict(name="Reduce load to 85%", load_mult=.85),
        dict(name="Reduce load to 70%", load_mult=.70),
        dict(name="Increase load by 25%", load_mult=1.25),
        dict(name="Ambient temperature +5 C", ambient_offset=5.0),
    ]
    if target:
        for day in (1, 7, 14):
            name = (f"Restore cooling efficiency in {day} day(s)" if target == "cooling"
                    else f"Repair {target} in {day} day(s)")
            out.append(dict(name=name, maintain=target, maintain_day=float(day)))
    for s in out:
        s["horizon_days"] = horizon_days
    return out


class TransformerSimulationAgent:
    """Runs scenarios on sampled copies of the twin belief through existing physics.

    Reuses whatif.Scenario and whatif.simulate (nominal physics and the twin's
    sampled posterior). The live twin is never modified. The existing simulator
    in this project is single-phase, so phase-imbalance scenarios are not
    supported and are reported in limitations.
    """

    name = "simulation"

    def __init__(self, narrator=None):
        self.narrator = narrator

    def run(self, twin, *, request: dict | list | None = None, diagnosis: dict | None = None,
            phase_data: dict | None = None,
            task: str = "Run what-if simulation and compare alternatives with the baseline",
            horizon_days: float = 30.0, samples: int = 200, seed: int = 7,
            scenario_id: str | None = None, narrator=None) -> dict:
        narrator = narrator if narrator is not None else self.narrator
        t0 = time.perf_counter()
        sid = scenario_id or f"whatif-{getattr(twin, 't_h', 0):.1f}"
        limitations = [
            "Simulations run on sampled copies of the twin belief (existing what-if engine); the live twin is untouched.",
            "Phase imbalance is modelled as extra winding hot-spot and losses on the most loaded phase through "
            "the existing nominal thermal model.",
            "Monte Carlo results are model estimates, not measurements.",
        ]
        try:
            result = self._run(twin, request, diagnosis, phase_data, sid, horizon_days, samples, seed, limitations)
        except Exception as e:                                    # noqa: BLE001 - safe failure result
            result = dict(
                agent=self.name, status="failed", scenario_id=sid, baseline_results={},
                alternative_results=[], comparison={},
                execution_time_ms=round(1000 * (time.perf_counter() - t0), 1),
                limitations=[f"Simulation failed: {type(e).__name__}: {e}", *limitations],
            )
        result["execution_time_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        result = add_explanation(result, narrator, "simulation", task)
        return SimulationOutput.model_validate(jsonable(result)).model_dump()

    def _run(self, twin, request, diagnosis, phase_data, sid, horizon_days, samples, seed, limitations) -> dict:
        phase_factors = None
        if phase_data and phase_data.get("imbalance_pct", 0.0) >= 2.0:
            phase_factors = list(phase_data.get("factors") or [1.0, 1.0, 1.0])
        baseline_spec = dict(name="Continue as now", horizon_days=horizon_days)
        if phase_factors:
            baseline_spec["phase_factors"] = phase_factors       # continue with the present imbalance
        if isinstance(request, dict) and request.get("baseline"):
            baseline_spec.update(request["baseline"])
            baseline_spec.setdefault("horizon_days", horizon_days)
            baseline_spec.setdefault("name", "Continue as now")
        baseline = Scenario(**baseline_spec).validate()
        if request is None:
            specs = default_scenarios(diagnosis, horizon_days, phase_data)
        elif isinstance(request, list):
            specs = request
        elif isinstance(request, dict) and "scenarios" in request:
            specs = request["scenarios"]
        else:
            raise ValueError("what-if request must be a list of scenarios or {'scenarios': [...]}")
        if not specs:
            raise ValueError("what-if request has no scenarios")
        if len(specs) > 8:
            raise ValueError("at most 8 what-if scenarios are allowed")

        base = simulate(twin, baseline, n=samples, seed=seed)
        base_summary = _summary(baseline, base)
        alts, rows = [], []
        for i, spec in enumerate(specs):
            if not isinstance(spec, dict):
                raise ValueError(f"scenario {i} must be an object")
            spec = dict(spec)
            spec.setdefault("name", f"Alternative {i + 1}")
            sc = Scenario(**spec).validate()
            r = simulate(twin, sc, n=samples, seed=seed)
            s = _summary(sc, r)
            alts.append(s)
            rows.append(s)

        target = ((diagnosis or {}).get("affected_component")
                  if (diagnosis or {}).get("category") in ("physical", "phase_imbalance") else None)
        target = target or base_summary["weakest_component"]
        comp_rows = []
        for s in rows:
            delta_health = round(s["end_health"].get(target, 0.0) - base_summary["end_health"].get(target, 0.0), 2)
            delta_p = round(s["p_fail"] - base_summary["p_fail"], 4)
            delta_rul = round(s["rul_days"]["p50"] - base_summary["rul_days"]["p50"], 1)
            comp_rows.append(dict(name=s["name"], delta_p_fail=delta_p, delta_rul_days=delta_rul,
                                  delta_target_health=delta_health, lowers_failure_risk=delta_p < 0))
        best_risk = min(comp_rows, key=lambda r: r["delta_p_fail"])["name"] if comp_rows else None
        best_health = max(comp_rows, key=lambda r: r["delta_target_health"])["name"] if comp_rows else None
        comparison = dict(
            target_component=target,
            baseline_p_fail=base_summary["p_fail"],
            alternatives=comp_rows,
            best_by_failure_risk=best_risk,
            best_by_target_health=best_health,
            load_reduction_supported=True,
            phase_imbalance_supported=True,
            phase_rebalance_supported=True,
        )
        return dict(
            agent=self.name, status="completed", scenario_id=sid,
            baseline_results=base_summary, alternative_results=alts,
            comparison=comparison, execution_time_ms=0.0, limitations=limitations,
        )
