"""The twin's NOMINAL physics model, built from datasheet-style constants.

It has the same structure as real transformer thermal guides (IEC 60076-7 style)
but none of the individual unit's true constants, which the twin must learn
around through its data-driven correction.
"""
import math

import numpy as np

from .asset import DT_H

RISE, LOSS_RATIO, OIL_EXP, TAU_H = 45.0, 6.0, 0.9, 3.0
GRADIENT, GRAD_EXP, FAN_ON = 22.0, 1.6, 60.0
COOL_LOSS, OIL_COOL_LOSS, GRAD_GAIN = 0.55, 0.25, 0.9     # effect of full damage
ACCEL = 1.5                                               # damage growth acceleration
HEALTHY_RATE = 1 / 150_000

FEATURES = ["1", "load", "load²", "voltage", "load²·voltage", "ambient", "top oil", "top oil²", "winding",
            "winding²", "ageing heat (48 h)", "load² (48 h)", "fan", "moisture curve", "humidity", "rain", "wind",
            "top oil·wind"]
N_MOD = 5                   # context terms that modulate a fault's fingerprint


def ageing_factor(hotspot):
    """Relative ageing rate of non-upgraded paper, V = 2^((T-98)/6)."""
    return np.minimum(2.0 ** ((np.asarray(hotspot, float) - 98) / 6), 40.0)


def oil_rise(load, fan, d_cool=0.0, d_oil=0.0, wind=3.0):
    cool = (1 - COOL_LOSS * d_cool) * (1 - OIL_COOL_LOSS * d_oil) * (.7 + .3 * fan) * (1 + .012 * (wind - 3))
    return RISE * ((1 + LOSS_RATIO * load ** 2) / (1 + LOSS_RATIO)) ** OIL_EXP / np.maximum(cool, .2)


def stress(top, hs, fan, load, volt, wet, d):
    """Relative damage speed per component. `d` is (5,) or (5, n)."""
    return np.stack(np.broadcast_arrays(
        .5 + .8 * fan,
        np.exp(np.minimum((top - 57) / 20, 3)) * (.8 + .6 * wet),
        np.exp(np.minimum((hs - 70) / 25, 3)) * (1 + .4 * d[4]),
        (.6 + ageing_factor(hs)) * (1 + .6 * d[1]),
        volt ** 4 * (.6 + .8 * load ** 2)))


class NominalModel:
    """Healthy-asset thermal model driven only by operating context."""

    def __init__(self):
        self.top = None

    def step(self, ctx):
        load, volt, amb, hum, rain, wind = (float(c) for c in ctx)
        K2 = load * load
        if self.top is None:
            self.top = amb + float(oil_rise(load, .4))
            self.heat48, self.k48 = 1.0, K2
        fan = 1 / (1 + math.exp(-(self.top - FAN_ON) / 4))
        cool = (.7 + .3 * fan) * (1 + .012 * (wind - 3))
        ss = RISE * ((1 + LOSS_RATIO * K2) / (1 + LOSS_RATIO)) ** OIL_EXP / cool
        self.top += (amb + ss - self.top) * (1 - math.exp(-DT_H / TAU_H))
        top = self.top
        hs = top + GRADIENT * load ** GRAD_EXP
        a = 1 - math.exp(-DT_H / 48)
        self.heat48 += (math.exp(min((hs - 80) / 25, 4)) - self.heat48) * a
        self.k48 += (K2 - self.k48) * a
        self.fan, self.hs = fan, hs
        self.wet = max(0., (hum - 65) / 35) * .5 + rain * .5
        x = np.array([1, load, K2, volt, K2 * volt, amb, top, top * top / 50, hs, hs * hs / 60, self.heat48,
                      self.k48, fan, math.exp(min((top - 50) / 35, 3)), hum, rain, wind, top * wind / 50])
        mod = np.array([1.0, K2, (top - amb) / 40, self.k48, fan])
        return x, mod
