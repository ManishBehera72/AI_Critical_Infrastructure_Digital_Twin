"""The twin: readings in, live asset state out.

    context -> expected healthy values -> residuals -> sensor checks
            -> joint damage/rate filter -> anomaly, diagnosis, RUL -> alerts

`Twin.step` accepts a Reading (time, context, sensors). It has no access to the
simulator or to true damage.
"""
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from . import physics
from .asset import (COMPONENTS, CONTEXT, CONTEXT_RANGE, DT_H, FAILURE_MODES, SENSOR_NAMES, SENSORS,
                    dependency_graph)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
NC, NS = len(COMPONENTS), len(SENSOR_NAMES)
LO = np.array([SENSORS[s][3] for s in SENSOR_NAMES], float)
HI = np.array([SENSORS[s][4] for s in SENSOR_NAMES], float)
CLO = np.array([CONTEXT_RANGE[c][0] for c in CONTEXT], float)
CHI = np.array([CONTEXT_RANGE[c][1] for c in CONTEXT], float)
EMA_A = 1 - math.exp(-DT_H / 6)         # 6 h smoothing for slow diagnostics
RUL_CAP_DAYS = 365.0
CLASSES = ["normal"] + COMPONENTS


class Model:
    """Learned parameters. Plain arrays and XGBoost JSON: no pickles."""

    def __init__(self, directory=MODEL_DIR):
        z = np.load(Path(directory) / "model.npz", allow_pickle=False)
        for k in z.files:
            setattr(self, k, z[k])
        self.meta = json.loads((Path(directory) / "meta.json").read_text())
        self.score_thr, self.forest_thr = self.meta["score_thr"], self.meta["forest_thr"]
        self.consistency_thr = self.meta["consistency_thr"]
        self._forest = self._xgb = None
        self.directory = Path(directory)

    @property
    def forest(self):
        if self._forest is None:            # refitted from stored healthy residuals; seeded, ~0.2 s
            self._forest = FastForest(fit_forest(self.healthy_z))
        return self._forest

    def spread(self, mod):
        """Healthy residual spread, relative to its average, for this operating context.

        The baseline is less exact when the asset runs hot, so tolerance widens there.
        """
        return np.exp(.5 * np.clip(mod @ self.G, -1.5, 5))

    @property
    def classifier(self):
        if self._xgb is None:
            import xgboost as xgb
            self._xgb = xgb.Booster({"nthread": 1})
            self._xgb.load_model(self.directory / "diagnosis.json")
        return self._xgb


def fit_forest(z):
    from sklearn.ensemble import IsolationForest
    return IsolationForest(n_estimators=64, max_samples=256, random_state=0).fit(z)


class FastForest:
    """Scores one sample against a fitted scikit-learn Isolation Forest, ~50x faster.

    Same trees and same score as `score_samples` (covered by a test); it only
    skips the per-call overhead that matters in a streaming loop.
    """

    def __init__(self, forest):
        from sklearn.ensemble._iforest import _average_path_length
        trees = [e.tree_ for e in forest.estimators_]
        n = max(t.node_count for t in trees)
        k = len(trees)
        self.feat, self.kids = np.zeros((k, n), int), np.zeros((k, n, 2), int)
        self.thr, self.depth = np.full((k, n), np.inf), np.zeros((k, n))
        for i, t in enumerate(trees):
            leaf = t.children_left < 0
            ids = np.arange(t.node_count)
            m = t.node_count
            self.feat[i, :m] = np.where(leaf, 0, t.feature)
            self.thr[i, :m] = np.where(leaf, np.inf, t.threshold)
            self.kids[i, :m, 0] = np.where(leaf, ids, t.children_left)
            self.kids[i, :m, 1] = np.where(leaf, ids, t.children_right)
            for a in ids[~leaf]:
                self.depth[i, [t.children_left[a], t.children_right[a]]] = self.depth[i, a] + 1
            self.depth[i, :m] += np.where(leaf, _average_path_length(t.n_node_samples), 0)
        self.levels = max(t.max_depth for t in trees)
        self.norm = k * _average_path_length([forest.max_samples_])[0]
        self.rows = np.arange(k)

    def score(self, x):
        x = np.asarray(x, np.float32)
        node = np.zeros(len(self.rows), int)
        for _ in range(self.levels):
            right = x[self.feat[self.rows, node]] > self.thr[self.rows, node]
            node = self.kids[self.rows, node, right.astype(int)]
        return 2 ** (-self.depth[self.rows, node].sum() / self.norm)


def fingerprint_terms(W, mod):
    """Linear and quadratic damage effect on each sensor in this context. W: (2, 5, mod, 12)."""
    return mod @ W[0], mod @ W[1]           # each (5, 12)


def fingerprint(AB, d):
    """Expected residual per sensor caused by damage d, and its Jacobian."""
    A, B = AB
    return d @ A + (d * d) @ B, A + 2 * d[:, None] * B       # (12,), (5, 12)


def fit_damage(AB, e, var0, masks, spread, iters=4):
    """Damage that best explains residual e, for many sensor subsets at once.

    masks: (h, 12) of 0/1. spread: unit-to-unit uncertainty of each sensor's fingerprint. Returns damage (h, 5) and misfit chi² (h,).
    """
    A, B = AB
    d = np.zeros((len(masks), NC))
    e = np.nan_to_num(e)
    eye = np.eye(NC) * 0.5                  # weak pull to zero
    for _ in range(iters):
        h = d @ A + (d * d) @ B
        J = A[None] + 2 * d[:, :, None] * B[None]
        w = masks / (var0 + (spread * h) ** 2)
        JW = J * w[:, None, :]
        rhs = (JW @ (e - h)[:, :, None])[:, :, 0] - .5 * d
        d = np.clip(d + np.linalg.solve(JW @ J.transpose(0, 2, 1) + eye, rhs[:, :, None])[:, :, 0], 0, 1.1)
    h = d @ A + (d * d) @ B
    w = masks / (var0 + (spread * h) ** 2)
    return d, (w * (e - h) ** 2).sum(1)


class Twin:
    def __init__(self, model: Model, seed=0, use_forest=True, use_classifier=True, sensor_checks=True):
        self.m = model
        self.use_forest, self.use_classifier, self.sensor_checks = use_forest, use_classifier, sensor_checks
        self.rng = np.random.default_rng(seed)
        self.nominal = physics.NominalModel()
        self.C = np.zeros((model.B.shape[0], NS))        # unit-specific correction
        self.tick = 0
        self.t_h = 0.0
        # filter state: damage (5) and growth rate (5, per 1000 h)
        self.x = np.zeros(2 * NC)
        self.P = np.diag([.02 ** 2] * NC + [.05 ** 2] * NC)
        self.e = np.zeros(NS)                            # smoothed residuals
        self.rel = np.ones(NS)                           # spread for the current context
        self.last3 = deque(maxlen=3)
        self.raw = deque(maxlen=16)
        self.sensor_state = {s: dict(status="ok", since=None) for s in SENSOR_NAMES}
        self.isolated = np.zeros(NS, bool)
        self.suspect = np.zeros(NS)
        self.clean_h = np.zeros(NS)
        self.jump_h = np.zeros(NC)
        self.settle = np.zeros(NS)
        self.last_ctx = np.array([.6, 1.02, 28, 62, 0, 3.0])
        self.ctx_bad = []
        self.profile = np.tile(self.last_ctx, (24, 1))   # learned hour-of-day pattern
        self.profile_n = np.zeros(24)
        self.temp_corr = np.zeros(2)
        self.stress_avg = np.full(NC, .8)
        self.anchor = np.full(NC, np.nan)                # damage when degradation became clear
        self.exposure = np.zeros(NC)                     # stress-hours since then
        self.score = self.chi_score = self.forest_score = 0.0
        self.misfit = 0.0
        self.above_h = self.damage_h = 0
        self.alert = None
        self.probs = {c: float(c == "normal") for c in CLASSES}
        self.events = []
        self.forecast_cache = None
        self.expected = self.virtual = np.zeros(NS)
        self.level = {c: "good" for c in COMPONENTS}

    # ---- commissioning ----------------------------------------------------
    def commission(self, readings):
        """Learn this unit's calibration from a period known to be healthy."""
        X, R = [], []
        for rd in readings:
            ctx = self._clean_context(rd)
            x, _ = self.nominal.step(ctx)
            self._learn_profile(rd.t_h, ctx)
            X.append((x - self.m.mu) / self.m.sd)
            R.append(rd.sensors)
        X, R = np.array(X)[96:], np.array(R)[96:]
        X[:, 0] = 1
        R = R - X @ self.m.B
        lam = np.full(X.shape[1], len(X) * self.m.meta["commission_ridge"])
        lam[0] = 1e-6
        for j in range(NS):
            ok = np.isfinite(R[:, j])
            if ok.sum() > 200:
                self.C[:, j] = np.linalg.solve(X[ok].T @ X[ok] + np.diag(lam), X[ok].T @ R[ok, j])
        self.t_h = readings[-1].t_h
        self.log("info", None, "Commissioning finished: healthy baseline learned for this unit")
        return self

    # ---- helpers ------------------------------------------------------------
    def log(self, level, component, text, factors=None):
        self.events.append(dict(t_h=self.t_h, level=level, component=component, text=text, factors=factors or []))

    def _clean_context(self, rd):
        c = np.asarray(rd.context, float).copy()
        bad = ~np.isfinite(c) | (c < CLO) | (c > CHI)
        self.ctx_bad = [CONTEXT[i] for i in np.flatnonzero(bad)]
        if bad.any():                       # fall back to the learned pattern for this hour
            h = int(rd.t_h % 24)
            fallback = self.profile[h] if self.profile_n[h] else self.last_ctx
            c[bad] = fallback[bad]
        self.last_ctx = c
        return c

    def _learn_profile(self, t_h, ctx):
        h = int(t_h % 24)
        self.profile_n[h] += 1
        self.profile[h] += (ctx - self.profile[h]) * max(1 / self.profile_n[h], 1 / 28)   # ~7 days

    @property
    def damage(self):
        return self.x[:NC]

    @property
    def damage_sd(self):
        return np.sqrt(np.diag(self.P)[:NC] + (.06 * self.x[:NC]) ** 2)

    @property
    def rate(self):
        """Growth rate per stress-hour. Damage does not heal, so a plateau in the evidence (sensors
        saturate late in life) must not cancel the average rate seen since degradation began."""
        k = physics.ACCEL
        with np.errstate(all="ignore"):
            avg = np.log((1 + k * self.damage) / (1 + k * self.anchor)) / k / self.exposure
        avg = np.where(self.exposure > 72, avg, 0)       # needs three days of evidence
        return np.maximum(np.maximum(self.x[NC:] / 1000, physics.HEALTHY_RATE), .85 * np.nan_to_num(avg))

    def degrading(self):
        """Components with statistically clear damage."""
        return self.damage - 1.64 * self.damage_sd > self.m.damage_floor

    def _corroborated(self, i):
        """True if component i still looks damaged after removing any one sensor."""
        masks = np.repeat((~self.isolated)[None].astype(float), NS, 0) - np.eye(NS)
        d, _ = fit_damage(self.AB, self.e, self.sigma_e ** 2, np.maximum(masks, 0), self.m.gain_spread)
        return d[:, i].min() > .35 * self.damage[i]

    # ---- main update ----------------------------------------------------------
    def step(self, rd):
        self.tick += 1
        self.t_h = rd.t_h
        ctx = self._clean_context(rd)
        if not self.ctx_bad:
            self._learn_profile(rd.t_h, ctx)
        x, mod = self.nominal.step(ctx)
        z = (x - self.m.mu) / self.m.sd
        z[0] = 1
        self.mod, self.ctx = mod, ctx
        self.AB = fingerprint_terms(self.m.W, mod)
        self.expected = z @ (self.m.B + self.C)
        self.rel = self.m.spread(mod)
        self.sigma_e = self.m.sigma_e * self.rel

        y = np.asarray(rd.sensors, float)
        valid = np.isfinite(y) & (y > LO) & (y < HI)
        resid = np.where(valid, y - self.expected, np.nan)
        self.y, self.valid = y, valid
        self.raw.append(np.where(valid, y, np.nan))
        self.last3.append(resid)
        med = _median3(self.last3)                       # removes single-sample spikes
        have = np.isfinite(med)
        self.e = np.where(have, self.e + EMA_A * (np.nan_to_num(med) - self.e), self.e)
        self.settle = np.maximum(self.settle - DT_H, 0)

        self._filter(med, have & ~self.isolated)
        h, _ = fingerprint(self.AB, self.damage)
        self.virtual = self.expected + h                 # twin's own estimate of every signal
        if self.tick % 4 == 0:
            self._hourly()
        return self

    def _filter(self, r, use):
        m, d, rate = self.m, self.x[:NC], self.x[NC:] / 1000
        i_top, i_wind = SENSOR_NAMES.index("top_oil"), SENSOR_NAMES.index("winding_temp")
        h, _ = fingerprint(self.AB, d)
        top, hs = self.expected[i_top] + h[i_top], self.expected[i_wind] + h[i_wind]
        n = self.nominal
        self.temp_corr += .002 * (np.array([self.expected[i_top] - n.top, self.expected[i_wind] - n.hs])
                                  - self.temp_corr)
        fan = 1 / (1 + math.exp(-(top - physics.FAN_ON) / 4))
        s = physics.stress(top, hs, fan, self.ctx[0], self.ctx[1], n.wet, d)
        self.exposure += s * DT_H
        self.stress_avg += (s - self.stress_avg) * (DT_H / 168)
        self.hotspot, self.top_oil = hs, top
        # predict
        g = s * (1 + physics.ACCEL * d) * DT_H
        F = np.eye(2 * NC)
        idx = np.arange(NC)
        F[idx, idx] += rate * s * physics.ACCEL * DT_H
        F[idx, idx + NC] = g / 1000
        self.x[:NC] = d + rate * g
        Q = np.concatenate([np.full(NC, 4e-7 * DT_H), np.full(NC, 5e-4 * DT_H)])
        self.P = F @ self.P @ F.T + np.diag(Q)
        # update; variances are inflated because residual errors are correlated in time
        if use.any():
            h, J = fingerprint(self.AB, self.x[:NC])
            H = np.zeros((int(use.sum()), 2 * NC))
            H[:, :NC] = J.T[use]
            innov = r[use] - h[use]
            R = ((m.sigma * self.rel)[use] ** 2 * m.inflation[use]) + 40 * (m.gain_spread[use] * h[use]) ** 2
            PHt = self.P @ H.T
            K = np.linalg.solve(H @ PHt + np.diag(R), PHt.T).T
            self.x = self.x + K @ innov
            I_KH = np.eye(2 * NC) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + (K * R) @ K.T
        self.x[:NC] = np.clip(self.x[:NC], 0, 1.05)
        self.x[NC:] = np.clip(self.x[NC:], 1000 * physics.HEALTHY_RATE, 60)

    # ---- hourly diagnostics -----------------------------------------------------
    def _hourly(self):
        m = self.m
        if self.sensor_checks:
            self._check_sensors()
        ok = ~self.isolated
        var = self.sigma_e ** 2
        zed = self.e / self.sigma_e
        self.z = zed
        self.chi_score = math.sqrt(float((np.minimum(zed[ok] ** 2, 400)).sum()) / max(ok.sum(), 1)) / m.score_thr
        if self.use_forest:
            zf = np.where(ok, zed, 0)
            self.forest_score = m.forest.score(zf) / m.forest_thr
        self.score = max(self.chi_score, self.forest_score)

        d_fit, chi = fit_damage(self.AB, self.e, var, ok[None].astype(float), m.gain_spread)
        self.misfit = float(chi[0]) / m.consistency_thr
        # sudden damage: let the filter jump instead of crawling
        gap = np.abs(d_fit[0] - self.damage)
        consistent = self.misfit < 1
        self.jump_h = np.where((gap > .10 + 2 * self.damage_sd) & consistent, self.jump_h + 1, 0)
        for i in np.flatnonzero(self.jump_h >= 3):
            self._reset_component(i, d_fit[0][i], .04, keep_rate=self.degrading()[i])
            self.jump_h[i] = 0

        self._diagnose(ok)
        self._alerts(consistent)

    def _reset_component(self, i, d, sd, keep_rate=False):
        self.x[i] = d
        if not keep_rate:
            self.anchor[i], self.exposure[i] = np.nan, 0
            self.x[NC + i] = 1000 * physics.HEALTHY_RATE
        for j in (i, NC + i):
            self.P[j, :] = self.P[:, j] = 0
        self.P[i, i], self.P[NC + i, NC + i] = sd ** 2, .3 ** 2

    def _check_sensors(self):
        m, ok = self.m, ~self.isolated
        raw = np.array(self.raw)
        n_valid = np.isfinite(raw).sum(0)
        full = len(raw) >= 8
        with np.errstate(all="ignore"):
            dif = np.abs(np.diff(raw[-8:], axis=0))
            stuck = full & (np.isfinite(raw[-8:]).all(0)) & (np.nanmax(np.nan_to_num(dif), 0) < 1e-3 * m.noise)
            detr = np.diff(raw, n=2, axis=0) if len(raw) > 3 else np.zeros((1, NS))
            rough = np.sqrt(np.nansum(detr ** 2, 0) / np.maximum(np.isfinite(detr).sum(0), 1) / 6) / m.noise
        missing = full & (np.isfinite(raw[-8:]).sum(0) <= 2)
        noisy = (len(raw) == 16) & (n_valid >= 10) & (rough > 3.5)
        for flag, name in ((missing, "missing"), (stuck, "stuck"), (noisy, "noisy")):
            for j in np.flatnonzero(flag & ok):
                self._isolate(j, name)
        ok = ~self.isolated

        # Drift or bias: one sensor disagrees while the rest tell a single story.
        self.suspect *= .9
        for _ in range(3):
            live = np.flatnonzero(ok & (self.settle == 0))
            if len(live) < 6:
                break
            if fit_damage(self.AB, self.e, self.sigma_e ** 2, ok[None].astype(float), m.gain_spread)[1][0] <= m.consistency_thr:
                break                       # one coherent story: nothing to look for
            masks = np.repeat(ok[None].astype(float), len(live) + 1, 0)
            masks[np.arange(1, len(live) + 1), live] = 0
            d, chi = fit_damage(self.AB, self.e, self.sigma_e ** 2, masks, m.gain_spread)
            order = np.argsort(chi[1:])
            best, second = order[0], order[1]
            j = live[best]
            clear = chi[1 + best] < .55 * chi[0] and chi[1 + second] > 1.5 * chi[1 + best]
            if not clear:
                break
            self.suspect[j] += 1
            if self.suspect[j] < 7:
                break
            self._isolate(j, "drifting", d[1 + best])
            ok = ~self.isolated

        # Return repaired sensors to service after a clean day
        for j in np.flatnonzero(self.isolated):
            off = abs(self.e[j] - (self.virtual[j] - self.expected[j]))
            limit = 3 * self.sigma_e[j] + 2 * m.gain_spread[j] * abs(self.virtual[j] - self.expected[j])
            healthy = not (missing[j] or stuck[j] or noisy[j]) and n_valid[j] >= 12 and off < limit
            self.clean_h[j] = self.clean_h[j] + 1 if healthy else 0
            if self.clean_h[j] >= 24:
                self.isolated[j] = False
                self.suspect[j] = 0
                self.sensor_state[SENSOR_NAMES[j]] = dict(status="ok", since=None)
                self.log("info", "sensors", f"{SENSORS[SENSOR_NAMES[j]][0]}: sensor back in service")

    def _isolate(self, j, kind, d_without=None):
        name = SENSOR_NAMES[j]
        self.isolated[j] = True
        self.clean_h[j] = 0
        self.sensor_state[name] = dict(status=kind, since=self.t_h)
        if d_without is not None:           # undo what the bad sensor made the filter believe
            gap = np.abs(d_without - self.damage)
            for i in np.flatnonzero(gap > .03):
                self._reset_component(i, d_without[i], .03, keep_rate=d_without[i] > .1)
        why = {"missing": "no valid data for 2 h", "stuck": "value frozen for 2 h",
               "noisy": "noise far above the sensor's normal level",
               "drifting": "disagrees with every related signal, which still agree with each other"}[kind]
        self.log("sensor", "sensors", f"Sensor fault, not asset fault: {SENSORS[name][0]} is {kind}",
                 [why, "Sensor excluded; the twin now uses its own estimate for this signal"])

    def _diagnose(self, ok):
        """Which component? Classifier and filter each vote; the product is the answer."""
        sig = np.maximum(self.damage - .02, 0) / np.sqrt(self.damage_sd ** 2 + .02 ** 2)
        p_f = np.concatenate([[math.exp(-.5 * min(sig.max(), 8) ** 2) + 1e-3], np.minimum(sig, 8) ** 2 / 8 + 1e-3])
        p_f /= p_f.sum()
        self.p_filter = p_f
        self.p_xgb = None
        if self.use_classifier:
            f = np.concatenate([np.where(ok, self.z, np.nan), self.mod[1:]])[None].astype(np.float32)
            self.p_xgb = self.m.classifier.inplace_predict(f)[0]
            p = np.sqrt(p_f * (self.p_xgb + 1e-3))
            p /= p.sum()
        else:
            p = p_f
        self.probs = dict(zip(CLASSES, (float(v) for v in p)))
        self.top_component = COMPONENTS[int(np.argmax(p[1:]))]

    def _alerts(self, consistent):
        # an inconsistent picture is a sensor question first: hold the asset alert
        if self.score > 1 and (consistent or self.above_h > 0 or not self.sensor_checks):
            self.above_h += 1
        elif self.score < .9:
            self.above_h = max(self.above_h - 2, 0)
        flagged = self.degrading()
        new = flagged & np.isnan(self.anchor)
        self.anchor[new], self.exposure[new] = self.damage[new], 0
        i = COMPONENTS.index(self.top_component)
        clear = flagged.any() and (consistent or not self.sensor_checks)
        pending = self.alert is None and (clear or self.above_h > 0)
        if pending and self.sensor_checks and not self._corroborated(i):
            clear = False                   # no single sensor may raise an asset alert
            self.above_h = min(self.above_h, 5)
        self.damage_h = self.damage_h + 1 if clear else 0
        if self.alert is None and ((self.above_h >= 6 and (flagged.any() or self.above_h >= 24))
                                   or self.damage_h >= 12):
            c = self.top_component
            self.alert = dict(t_h=self.t_h, component=c)
            self.P[NC:, NC:][np.diag_indices(NC)] += flagged * .3 ** 2     # growth rate is changing: relearn it
            self.log("warning", c, f"Abnormal behaviour: {FAILURE_MODES[c]} suspected", self.evidence(c))
        elif self.alert is not None:
            self.alert["component"] = self.top_component
            if self.above_h == 0 and not flagged.any():
                self.alert = None
                self.log("info", None, "Behaviour back to normal")
        rank = ["good", "warning", "serious", "critical"]
        for i, c in enumerate(COMPONENTS):
            d = self.damage[i]
            if not flagged[i] or self.alert is None:
                new = "good"
            else:
                rul = self.quick_rul(i)
                new = ("critical" if d > .65 or rul < 7 else "serious" if d > .35 or rul < 21 else "warning")
            old = self.level[c]
            if rank.index(new) > rank.index(old) and new in ("serious", "critical"):
                self.log(new, c, f"{FAILURE_MODES[c]}: condition now {new}", self.evidence(c))
            # hysteresis: only step down when clearly better
            if rank.index(new) >= rank.index(old) or new == "good" or d < .3:
                self.level[c] = new

    def quick_rul(self, i):
        d, k = min(self.damage[i], .999), physics.ACCEL
        return math.log((1 + k) / (1 + k * d)) / (k * max(self.rate[i], 1e-7) * self.stress_avg[i]) / 24

    # ---- explanations ---------------------------------------------------------------
    def contributions(self, component):
        """Signals that support this component, by deviation from the context-aware baseline."""
        i = COMPONENTS.index(component)
        A, B = self.AB
        d = max(self.damage[i], .1)
        effect = (d * A[i] + d * d * B[i]) / self.sigma_e
        z = np.where(self.isolated, 0, self.e / self.sigma_e)
        weight = np.where(effect * z > 0, np.minimum(np.abs(effect), np.abs(z)), 0)
        out = []
        for j in np.argsort(-weight)[:4]:
            if weight[j] > 1.5:
                s = SENSOR_NAMES[j]
                out.append(dict(sensor=s, label=SENSORS[s][0], unit=SENSORS[s][1], z=float(z[j]),
                                expected=float(self.expected[j]), deviation=float(self.e[j]),
                                weight=float(weight[j])))
        total = sum(o["weight"] for o in out) or 1
        for o in out:
            o["share"] = o["weight"] / total
        return out

    def evidence(self, component):
        return [f"{c['label']} {'above' if c['deviation'] > 0 else 'below'} expected by "
                f"{abs(c['deviation']):.3g} {c['unit']} for the present load and weather"
                for c in self.contributions(component)]

    def causal_paths(self):
        """Trace damaged components back to upstream components that also show damage."""
        g, out = dependency_graph(), []
        bad = {c for c, f in zip(COMPONENTS, self.degrading()) if f}
        for c in bad:
            for u in g.predecessors(c):
                if u in bad:
                    out.append(dict(cause=u, effect=c, mechanism=g[u][c]["mechanism"], observed=True))
            for v in g.successors(c):
                if v not in bad:
                    out.append(dict(cause=c, effect=v, mechanism=g[c][v]["mechanism"], observed=False))
        return out

    def confidence(self):
        """1 = all signals usable and consistent."""
        c = 1 - .5 * self.isolated.mean() * 2 - .15 * len(self.ctx_bad)
        if self.misfit > 1:
            c -= .15
        return float(np.clip(c, .1, 1))

    # ---- uncertainty-aware forecast ----------------------------------------------------
    def sample_state(self, n, rng):
        """Draw plausible (damage, rate, acceleration) triples from the filter posterior."""
        w, v = np.linalg.eigh(self.P)
        s = self.x[:, None] + v @ (np.sqrt(np.maximum(w, 0))[:, None] * rng.normal(size=(2 * NC, n)))
        d = np.clip(s[:NC] + .06 * self.damage[:, None] * rng.normal(size=(NC, n)), 0, 1)
        cv = np.minimum(np.sqrt(np.diag(self.P)[NC:]) / (1000 * self.rate), 1.0)[:, None]
        shock = (s[NC:] - self.x[NC:, None]) / np.sqrt(np.diag(self.P)[NC:])[:, None]
        r = self.rate[:, None] * np.exp(cv * shock)       # log-normal: a rate cannot be negative
        r = np.where(self.degrading()[:, None], r, physics.HEALTHY_RATE)
        k = np.clip(rng.normal(physics.ACCEL, .29, (NC, n)), .6, 2.6)
        return d, r, k

    def _life(self, d, r, k, s):
        """Days to full damage, including feedback: damage raises temperature, which raises stress.

        Integrates dd / (r s(d) (1 + k d)) over a damage grid, with s(d) averaged over the daily cycle.
        """
        grid = np.linspace(0, 1, 21)
        load, volt, amb, hum, rain, wind = self.profile[::3].T[:, :, None]
        wet = np.maximum(0, (hum - 65) / 35) * .5 + rain * .5
        life = np.empty_like(d)
        for i in range(NC):
            dm = np.repeat(self.damage[:, None, None], len(grid), 2)
            dm[i, 0] = grid
            top = amb + 25
            for _ in range(4):              # settle the fan/temperature loop
                fan = 1 / (1 + np.exp(-(top - physics.FAN_ON) / 4))
                top = amb + physics.oil_rise(load, fan, dm[0], dm[1], wind) + self.temp_corr[0]
            hs = top + physics.GRADIENT * load ** physics.GRAD_EXP * (1 + physics.GRAD_GAIN * dm[2])
            si = physics.stress(top, hs, fan, load, volt, wet, dm)[i].mean(0)
            si = si / np.interp(self.damage[i], grid, si)
            speed = (1 + k[i][:, None] * grid) * si                 # (n, grid)
            cum = np.zeros_like(speed)
            cum[:, 1:] = np.cumsum((1 / speed[:, 1:] + 1 / speed[:, :-1]) / 2 * np.diff(grid), 1)
            pos = np.minimum(d[i], .9999) * (len(grid) - 1)
            lo = pos.astype(int)
            rows = np.arange(len(lo))
            at = cum[rows, lo] + (pos - lo) * (cum[rows, lo + 1] - cum[rows, lo])
            life[i] = (cum[:, -1] - at) / (r[i] * s[i]) / 24
        return life

    def forecast(self, horizons=(7, 14, 30), n=600):
        """RUL distribution and failure probability if operation continues as it is now."""
        rng = np.random.default_rng(12345)
        d, r, k = self.sample_state(n, rng)
        s = self.stress_avg[:, None] * np.exp(rng.normal(0, .10, (NC, n)))
        life = self._life(d, r, k, s)
        life = np.minimum(life, RUL_CAP_DAYS * 10)
        system = life.min(0)
        q = lambda a: [float(min(v, RUL_CAP_DAYS)) for v in np.quantile(a, [.1, .5, .9])]
        return dict(rul=q(system), rul_component={c: q(life[i]) for i, c in enumerate(COMPONENTS)},
                    p_fail={h: float((system <= h).mean()) for h in horizons},
                    p_fail_component={c: {h: float((life[i] <= h).mean()) for h in horizons}
                                      for i, c in enumerate(COMPONENTS)})

    def maintenance_done(self, component):
        """The owner reports a repair, so reset that component's belief."""
        i = COMPONENTS.index(component)
        self._reset_component(i, .01, .02)
        self.P[NC + i, NC + i] = .05 ** 2
        self.e[:] = 0
        self.last3.clear()
        self.above_h, self.alert = 0, None
        self.settle[:] = 24
        self.level[component] = "good"
        self.log("info", component, f"Maintenance recorded: {component}")

    def health(self):
        return {c: float(100 * (1 - min(v, 1))) for c, v in zip(COMPONENTS, self.damage)}


def _median3(buf):
    a = np.array(buf)
    if len(a) < 3:
        return a[-1]
    s = np.sort(a, axis=0)                  # NaN sorts last
    n = np.isfinite(a).sum(0)
    return np.where(n == 3, s[1], np.where(n == 2, (s[0] + s[1]) / 2, np.where(n == 1, s[0], np.nan)))
