"""Prediction Agent: wraps the existing twin forecast (failure risk and RUL)."""
from __future__ import annotations

import numpy as np

from ..asset import COMPONENTS
from .llm import add_explanation
from .state import PredictionOutput, jsonable

HORIZONS = (7, 14, 30)


class TransformerPredictionAgent:
    """Estimates failure probability, remaining useful life and degradation trend.

    Reuses Twin.forecast(), Twin.health(), Twin.damage, Twin.rate and Twin.evidence.
    It does not train or replace any model, and it never reads ground truth.
    """

    name = "prediction"

    def __init__(self, narrator=None):
        self.narrator = narrator

    def run(self, twin, *, diagnosis: dict | None = None,
            task: str = "Predict future transformer condition, failure risk and RUL", narrator=None) -> dict:
        narrator = narrator if narrator is not None else self.narrator
        result = self._analyze(twin, diagnosis)
        result = add_explanation(result, narrator, "prediction", task)
        return PredictionOutput.model_validate(jsonable(result)).model_dump()

    def _analyze(self, twin, diagnosis) -> dict:
        fc = twin.forecast(horizons=HORIZONS, n=400)
        health = twin.health()
        degrading = twin.degrading()
        trend = {}
        for i, c in enumerate(COMPONENTS):
            trend[c] = dict(
                health_pct=round(float(health[c]), 2),
                damage=round(float(twin.damage[i]), 4),
                degrading=bool(degrading[i]),
                growth_rate_per_1000h=round(float(twin.x[len(COMPONENTS) + i]), 4),
                rul_days=dict(p10=round(float(fc["rul_component"][c][0]), 1),
                              p50=round(float(fc["rul_component"][c][1]), 1),
                              p90=round(float(fc["rul_component"][c][2]), 1)),
                p_fail_30d=round(float(fc["p_fail_component"][c][30]), 4),
            )
        top = max(COMPONENTS, key=lambda c: fc["p_fail_component"][c][30])
        load, _volt, amb = (float(v) for v in twin.last_ctx[:3])
        factors: list[str] = []
        if twin.alert is not None:
            comp = twin.alert["component"]
            factors.extend(twin.evidence(comp)[:3])
            factors.append(f"Active alert on {comp}: estimated health {health[comp]:.1f}%")
        factors.append(f"Operating context: load {load:.2f} pu, ambient {amb:.1f} C")
        bad = [s for s, v in twin.sensor_state.items() if v["status"] != "ok"]
        if bad:
            factors.append(f"{len(bad)} sensor(s) excluded; data confidence is {twin.confidence():.2f}")
        if diagnosis and diagnosis.get("fault_detected"):
            factors.append(f"Diagnosis: {diagnosis.get('fault_type')} ({diagnosis.get('category')})")

        meta = getattr(twin.m, "meta", {}) or {}
        model_version = (f"existing twin model (model.npz + diagnosis.json); trained units "
                         f"{meta.get('train_units', 'unknown')}; train seeds {meta.get('train_seeds', 'unknown')}")
        limitations = [
            "RUL is capped at 365 days and assumes the present daily load and weather profile continues.",
            "Predictions use only the twin belief (readings and context); ground-truth damage and failure times "
            "are never inputs.",
        ]
        if twin.alert is None:
            limitations.append("No degradation is currently detected; the forecast reflects normal ageing only.")
        if bad:
            limitations.append("Excluded sensors reduce confidence in the forecast.")

        failure_risk = {f"{h}d": round(float(fc["p_fail"][h]), 4) for h in HORIZONS}
        failure_risk["by_component_30d"] = {c: round(float(fc["p_fail_component"][c][30]), 4) for c in COMPONENTS}
        return dict(
            agent=self.name, status="completed",
            failure_risk=failure_risk,
            prediction_horizon="7, 14 and 30 days ahead; full-life RUL distribution",
            rul_estimate=round(float(fc["rul"][1]), 1),
            rul_range=[round(float(fc["rul"][0]), 1), round(float(fc["rul"][2]), 1)],
            degradation_trend=trend,
            contributing_factors=factors,
            model_version=model_version,
            confidence=round(float(twin.confidence()), 4),
            highest_risk_component=top,
            limitations=limitations,
        )
