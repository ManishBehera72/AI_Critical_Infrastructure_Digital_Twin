"""What-if simulation on a COPY of the twin's belief (FR-12, FR-13).

A Monte Carlo of plausible (damage, rate) states is run forward hour by hour
through the nominal physics, so load, weather, health changes and maintenance
timing act through temperature and stress rather than through fixed multipliers.
"""
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import physics
from .asset import COMPONENTS

NC = len(COMPONENTS)


@dataclass
class Scenario:
    name: str = "Continue as now"
    load_mult: float = 1.0
    ambient_offset: float = 0.0
    heavy_rain: bool = False
    extra_damage: dict = field(default_factory=dict)    # component -> added damage 0..1
    maintain: str | None = None                         # component to repair
    maintain_day: float = 0.0
    horizon_days: float = 30.0
    phase_factors: list | None = None                   # [A, B, C] load sharing relative to the mean; None = balanced

    def validate(self):
        ok = (0 <= self.load_mult <= 2 and -20 <= self.ambient_offset <= 20 and 1 <= self.horizon_days <= 120
              and 0 <= self.maintain_day <= 120 and all(c in COMPONENTS and -1 <= v <= 1
                                                       for c, v in self.extra_damage.items())
              and (self.maintain is None or self.maintain in COMPONENTS)
              and (self.phase_factors is None or (len(self.phase_factors) == 3 and all(
                  isinstance(v, (int, float)) and 0.1 <= v <= 2.0 for v in self.phase_factors))))
        if not ok:
            raise ValueError("scenario value out of range")
        return self


def simulate(twin, sc: Scenario, n=300, seed=7):
    """Returns percentile trajectories, failure times and summary numbers. Does not modify `twin`."""
    t0 = time.perf_counter()
    sc.validate()
    rng = np.random.default_rng(seed)
    d, r, k = twin.sample_state(n, rng)
    for c, v in sc.extra_damage.items():
        i = COMPONENTS.index(c)
        d[i] = np.clip(d[i] + v, 0, .999)
    model_err = np.exp(rng.normal(0, .10, (NC, n)))
    load_err = np.exp(rng.normal(0, .02, n))
    prof, corr, start = twin.profile, twin.temp_corr, twin.t_h
    pf = sc.phase_factors
    phase_peak = max(pf) if pf else 1.0
    phase_heat = math.sqrt(sum(v * v for v in pf) / 3) if pf else 1.0
    top = np.full(n, twin.top_oil, float)
    hours = int(sc.horizon_days * 24)
    decay = 1 - math.exp(-1 / physics.TAU_H)
    fail_t = np.full((NC, n), np.inf)
    dead = np.zeros((NC, n), bool)
    keep = max(hours // 240, 1)
    tr = {q: [] for q in ("t", "health", "hotspot", "risk")}
    peak, aged = np.zeros(n), np.zeros(n)
    m = COMPONENTS.index(sc.maintain) if sc.maintain else None
    repaired = False
    for h in range(hours + 1):
        if m is not None and not repaired and h >= sc.maintain_day * 24:
            alive = ~dead.any(0)                    # a repair cannot undo an earlier failure
            d[m] = np.where(alive, .01, d[m])
            r[m] = np.where(alive, physics.HEALTHY_RATE, r[m])
            repaired = True
        load, volt, amb, hum, rain, wind = prof[int((start + h) % 24)]
        K = max(load * sc.load_mult, .02) * load_err
        K_hot, K_loss = K * phase_peak, K * phase_heat      # both equal K when balanced
        amb, rain = amb + sc.ambient_offset, max(rain, .9 if sc.heavy_rain else 0)
        wet = max(0., (hum - 65) / 35) * .5 + rain * .5
        fan = 1 / (1 + np.exp(-(top - physics.FAN_ON) / 4))
        ss = amb + physics.oil_rise(K_loss, fan, d[0], d[1], wind) + corr[0]
        top = top + (ss - top) * decay
        hs = top + physics.GRADIENT * K_hot ** physics.GRAD_EXP * (1 + physics.GRAD_GAIN * d[2]) + corr[1] - corr[0]
        s = physics.stress(top, hs, fan, K_hot, volt, wet, d)
        if h % keep == 0:
            tr["t"].append(h / 24)
            tr["health"].append(np.quantile(100 * (1 - d.max(0)), [.1, .5, .9]))
            tr["hotspot"].append(np.quantile(hs, [.1, .5, .9]))
            tr["risk"].append(float(dead.any(0).mean()))
        d = np.where(dead, d, np.minimum(d + r * s * model_err * (1 + k * d), 1.0))
        new = (d >= 1) & ~dead
        fail_t[new] = (h + 1) / 24
        dead |= new
        peak = np.maximum(peak, hs)
        aged += physics.ageing_factor(hs)
    first = fail_t.min(0)
    # RUL beyond the horizon: continue analytically from the end state
    life = np.log((1 + k) / (1 + k * np.minimum(d, .9999))) / (k * r * s * model_err) / 24 + sc.horizon_days
    rul = np.minimum(np.where(np.isfinite(first), first, life.min(0)), 365)
    p_comp = np.isfinite(fail_t).mean(1)
    weakest = COMPONENTS[int(np.argmax(p_comp if p_comp.max() > 0 else d.mean(1)))]
    return dict(
        scenario=asdict(sc), t=tr["t"], health=np.round(tr["health"], 2).tolist(),
        hotspot=np.round(tr["hotspot"], 2).tolist(), risk=tr["risk"],
        p_fail=float(np.isfinite(first).mean()), rul=[float(v) for v in np.quantile(rul, [.1, .5, .9])],
        end_health={c: float(100 * (1 - np.median(d[i]))) for i, c in enumerate(COMPONENTS)},
        p_component=dict(zip(COMPONENTS, p_comp.tolist())), weakest=weakest,
        peak_hotspot=float(np.median(peak)), ageing_days=float(np.median(aged)) / 24,
        ms=1000 * (time.perf_counter() - t0), fail_samples=fail_t)
