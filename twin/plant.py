"""Ground-truth transformer simulator (the 'physical asset').

Only this file knows the true damage. The twin sees `Reading` objects, which
carry noisy sensors and operating context and nothing else. Every unit draws its
own thermal constants, fault gains and ageing exponents, so the twin's nominal
model is always somewhat wrong - as it would be on a real transformer.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np

from .asset import (COMPONENTS, CONTEXT, DT_H, PHASE_IMBALANCE_PRESETS, PHASES, RATED_CURRENT_A,
                    SENSOR_NAMES, SENSORS)

NOISE = dict(top_oil=0.6, bottom_oil=0.6, fan_current=0.25, oil_level=0.5, moisture=0.7,
             winding_temp=0.9, h2=3.0, c2h2=0.4, co=10.0, vibration=0.06, vib_harm=0.008, acoustic=0.5)
_NOISE = np.array([NOISE[s] for s in SENSOR_NAMES])
HEALTHY_RATE = 1 / 150_000  # damage per hour: IEC 60076-7 normal insulation life at 98 °C
SENSOR_FAULTS = ("dropout", "stuck", "drift", "bias", "noise")


@dataclass
class Reading:
    """What leaves the substation. This is the twin's only input."""
    t_h: float
    context: np.ndarray     # order of asset.CONTEXT
    sensors: np.ndarray     # order of asset.SENSOR_NAMES, NaN = no data


class Plant:
    def __init__(self, seed=0, base_load=None, mean_ambient=None):
        r = self.rng = np.random.default_rng(seed)
        u = lambda c, f: float(c * (1 + r.uniform(-f, f)))
        self.p = dict(
            rise=u(45, .10), loss_ratio=u(6, .15), n=u(.9, .05), tau=u(3.0, .15),
            grad=u(22, .10), grad_exp=u(1.6, .06), cool_gain=u(.55, .15), fan_on=u(60, .03),
            wind=u(.012, .3), gas_tau=u(48, .15), age_w=u(25, .15), age_o=u(20, .15),
            age_k=u(6, .08),
            load_exp=u(2, .12), volt_exp=u(4, .2),
        )
        self.gain = {c: u(1, .12) for c in ("grad", "h2_w", "h2_i", "c2h2", "co", "moist_i", "moist_o",
                                            "level", "vib", "harm", "ac")}
        self.offset = r.normal(0, 1, len(SENSOR_NAMES)) * 2 * _NOISE     # calibration offsets
        self.k = r.uniform(1.0, 2.0, 5)             # damage acceleration
        self.d = r.uniform(0, 0.02, 5)              # hidden damage: 0 = new, 1 = failed
        self.rate = np.full(5, HEALTHY_RATE)
        self.rate_noise = np.zeros(5)
        self.base_load = base_load if base_load is not None else r.uniform(.55, .70)
        self.mean_ambient = mean_ambient if mean_ambient is not None else r.uniform(22, 33)
        self.t_h = 0.0
        self.load_ar = self.amb_ar = 0.0
        self.raining = 0.0
        self.wind = 3.0
        self.top = self.mean_ambient + 25
        self.gas = np.array([30.0, 1.5, 330.0])
        self.hotspot = self.top + 10
        # operator / judge controls
        self.load_mult, self.ambient_offset, self.force_rain = 1.0, 0.0, False
        self.sensor_faults = {}
        self.phase_factors = [1.0, 1.0, 1.0]          # three-phase load sharing; balanced by default
        self.K = None                                # last total load, pu
        self.failed = None
        self.fail_t = None

    # ---- controls -------------------------------------------------------
    def degrade(self, component, days_to_failure):
        """Start a progressive fault that takes about this long at normal stress."""
        i = COMPONENTS.index(component)
        k = self.k[i]
        remaining = math.log((1 + k) / (1 + k * self.d[i])) / k
        self.rate[i] = remaining / (days_to_failure * 24)

    def damage(self, component, amount):
        """Sudden loss, e.g. a fan bank trips."""
        i = COMPONENTS.index(component)
        self.d[i] = min(self.d[i] + amount, .98)

    def repair(self, component):
        i = COMPONENTS.index(component)
        self.d[i] = self.rng.uniform(0, .02)
        self.rate[i] = HEALTHY_RATE
        if self.failed == component:
            self.failed = self.fail_t = None

    def fault_sensor(self, sensor, mode, magnitude=12.0):
        if sensor not in SENSORS or mode not in SENSOR_FAULTS:
            raise ValueError("unknown sensor or fault mode")
        self.sensor_faults[sensor] = dict(mode=mode, t0=self.t_h, mag=magnitude, held=None,
                                          sign=float(self.rng.choice([-1, 1])))

    def fix_sensor(self, sensor):
        self.sensor_faults.pop(sensor, None)

    def set_phase_imbalance(self, phase="B", severity="moderate"):
        """Set three-phase load sharing. Balanced by default. Uses no random numbers."""
        if phase not in PHASES:
            raise ValueError("unknown phase")
        if severity == "clear":
            self.phase_factors = [1.0, 1.0, 1.0]
            return
        if severity not in PHASE_IMBALANCE_PRESETS:
            raise ValueError("unknown imbalance severity")
        i = PHASES.index(phase)
        peak, mid, low = PHASE_IMBALANCE_PRESETS[severity]
        f = [0.0, 0.0, 0.0]
        f[i], f[(i + 1) % 3], f[(i + 2) % 3] = peak, mid, low
        self.phase_factors = f

    def phase_reading(self):
        """Per-phase currents and voltages for the agent layer. Not part of Reading and no RNG."""
        K = self.K if self.K is not None else self.base_load
        f = self.phase_factors
        mean = sum(f) / 3
        currents = [K * v * RATED_CURRENT_A for v in f]
        volts = [11000 / math.sqrt(3) * (1 - 0.045 * (K * v) ** 1.2) for v in f]
        unbalance = max(abs(v - mean) for v in f) / mean * 100.0
        a = complex(-0.5, math.sqrt(3) / 2)
        ia, ib, ic = currents[0], currents[1] * a * a, currents[2] * a
        i1 = (ia + a * ib + a * a * ic) / 3
        i2 = (ia + a * a * ib + a * ic) / 3
        neg = abs(i2) / abs(i1) * 100.0 if abs(i1) > 1e-9 else 0.0
        sev = ("critical" if unbalance >= 30 else "high" if unbalance >= 15 else "moderate" if unbalance >= 5
               else "low" if unbalance >= 2 else "none")
        return dict(
            phase_names=list(PHASES), currents_a=[round(v, 1) for v in currents],
            voltages_v=[round(v, 1) for v in volts], load_pu=round(float(K), 3),
            factors=[round(v, 3) for v in f], imbalance_pct=round(unbalance, 2),
            negative_sequence_pct=round(neg, 2),
            affected_phase=(PHASES[max(range(3), key=lambda j: f[j])] if unbalance >= 2 else None),
            severity=sev,
        )

    def clone(self):
        return copy.deepcopy(self)

    # ---- physics --------------------------------------------------------
    def _environment(self):
        r, hr, day = self.rng, self.t_h % 24, int(self.t_h // 24)
        self.load_ar = .97 * self.load_ar + r.normal(0, .010)
        shape = (.80 + .28 * math.exp(-((hr - 11) / 3.2) ** 2) + .42 * math.exp(-((hr - 20) / 2.6) ** 2))
        weekend = .90 if day % 7 >= 5 else 1.0
        load = max(.05, (self.base_load * shape * weekend + self.load_ar) * self.load_mult)
        self.amb_ar = .995 * self.amb_ar + r.normal(0, .22)
        if self.raining > 0:
            self.raining = 0.0 if r.random() < .06 else self.raining
        elif r.random() < .004:
            self.raining = r.uniform(.3, 1)
        rain = max(self.raining, .9 if self.force_rain else 0.0)
        amb = (self.mean_ambient + 5 * math.sin((hr - 9) / 24 * 2 * math.pi) + self.amb_ar
               - 3 * rain + self.ambient_offset)
        hum = min(100., max(15., 62 - 1.3 * (amb - 28) + 30 * rain + r.normal(0, 1.5)))
        self.wind = max(0., .95 * self.wind + .05 * 3 + r.normal(0, .35))
        volt = 1.02 - .03 * (load - .6) + r.normal(0, .003)
        return load, volt, amb, hum, rain, self.wind

    def step(self) -> Reading:
        p, g = self.p, self.gain
        K, V, amb, hum, rain, wind = ctx = self._environment()
        d_cool, d_oil, d_wind, d_ins, d_core = self.d
        self.K = K
        f = self.phase_factors
        phase_peak = max(f)
        phase_heat = math.sqrt(sum(v * v for v in f) / 3)
        K_hot, K_loss = K * phase_peak, K * phase_heat       # both equal K when balanced
        K2 = K_loss * K_loss
        K2_hot = K_hot * K_hot

        fan = 1 / (1 + math.exp(-(self.top - p["fan_on"]) / 4))
        cool = ((1 - p["cool_gain"] * d_cool) * (1 - .25 * d_oil) * (.7 + .3 * fan)
                * (1 + p["wind"] * (wind - 3)))
        rise_ss = p["rise"] * ((1 + p["loss_ratio"] * K2) / (1 + p["loss_ratio"])) ** p["n"] / max(cool, .2)
        self.top += (amb + rise_ss - self.top) * (1 - math.exp(-DT_H / p["tau"]))
        rise = self.top - amb
        self.hotspot = hs = self.top + p["grad"] * K_hot ** p["grad_exp"] * (1 + .9 * g["grad"] * d_wind)
        A = math.exp(min((hs - 80) / 25, 4))
        target = np.array([20 + 15 * A + g["h2_w"] * 160 * d_wind * (.5 + K2_hot) + g["h2_i"] * 70 * d_ins + 30 * d_core,
                           1 + .5 * A + g["c2h2"] * 30 * d_wind * (.5 + K2_hot),
                           250 + 120 * A + g["co"] * 550 * d_ins + 60 * d_wind])
        self.gas += (target - self.gas) * (1 - math.exp(-DT_H / p["gas_tau"]))

        y = np.array([
            self.top,
            amb + .55 * rise * (1 + .25 * d_cool),
            .5 + 12 * fan * (1 - .5 * d_cool),
            70 + .25 * (self.top - 50) - 35 * g["level"] * d_oil,
            10 * math.exp((self.top - 50) / 35) * (1 + 1.6 * g["moist_i"] * d_ins + .9 * g["moist_o"] * d_oil),
            hs, *self.gas,
            2.0 * V * V * (1 + .25 * K2) * (1 + 1.6 * g["vib"] * d_core),
            .15 * (1 + .2 * K2) * (1 + 2 * g["harm"] * d_core ** 1.3),
            58 + 40 * (V - 1) + 3 * K2 + 4 * fan + 9 * g["ac"] * d_core,
        ])

        # Hidden damage growth: true stress laws, with slowly varying randomness
        wet = max(0., (hum - 65) / 35) * .5 + rain * .5
        V_age = min(2 ** ((hs - 98) / p["age_k"]), 40)      # IEC 60076-7, non-upgraded paper
        s = np.array([
            .5 + .8 * fan,
            math.exp(min((self.top - 57) / p["age_o"], 3)) * (.8 + .6 * wet),
            math.exp(min((hs - 70) / p["age_w"], 3)) * (1 + .4 * d_core),
            (.6 + V_age) * (1 + .6 * d_oil),
            V ** p["volt_exp"] * (.6 + .8 * K_hot ** p["load_exp"]),
        ])
        self.rate_noise = .99 * self.rate_noise + self.rng.normal(0, .03, 5)
        self.d = np.minimum(self.d + self.rate * s * (1 + self.k * self.d) * np.exp(self.rate_noise) * DT_H, 1.0)
        self.t_h += DT_H
        if self.failed is None and self.d.max() >= 1:
            self.failed, self.fail_t = COMPONENTS[int(self.d.argmax())], self.t_h

        y = y + self.offset + self.rng.normal(0, 1, len(y)) * _NOISE
        self._apply_sensor_faults(y)
        noisy_ctx = np.array(ctx) + self.rng.normal(0, 1, 6) * [.004, .001, .2, 1., 0., .2]
        noisy_ctx[3] = min(100., noisy_ctx[3])
        return Reading(self.t_h, noisy_ctx, y)

    def _apply_sensor_faults(self, y):
        for name, f in self.sensor_faults.items():
            j, age = SENSOR_NAMES.index(name), self.t_h - f["t0"]
            if f["mode"] == "dropout":
                y[j] = np.nan
            elif f["mode"] == "stuck":
                f["held"] = y[j] if f["held"] is None else f["held"]
                y[j] = f["held"]
            elif f["mode"] == "drift":              # reaches full magnitude in 5 days
                y[j] += f["sign"] * f["mag"] * _NOISE[j] * min(age / 120, 3)
            elif f["mode"] == "bias":
                y[j] += f["sign"] * f["mag"] * _NOISE[j]
            elif f["mode"] == "noise":
                y[j] += self.rng.normal(0, f["mag"] * _NOISE[j])

    def truth(self):
        """Evaluation only. Never passed to the twin."""
        return dict(damage=self.d.copy(), hotspot=self.hotspot, top_oil=self.top,
                    failed=self.failed, fail_t=self.fail_t)


def run(plant: Plant, days: float):
    return [plant.step() for _ in range(int(days * 24 / DT_H))]
