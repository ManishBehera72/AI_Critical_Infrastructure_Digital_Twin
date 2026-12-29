"""Runs a source (simulator or replay) through the twin and serves the operator's view.

Truth handling (NFR-06): `source.truth()` is read here only to fill the separate
`truth` block for the evaluation view. It is never passed to the twin or planner.
"""
import threading
from pathlib import Path

import numpy as np

from . import planner
from .asset import (COMPONENT_NAMES, COMPONENTS, CONTEXT, CONTEXT_INFO, DT_H, EDGES, FAILURE_MODES,
                    OPERATING_AGE_YEARS, SENSOR_NAMES, SENSORS, TICKS_PER_DAY)
from .pipeline import Model, Twin
from .plant import SENSOR_FAULTS, Plant, run
from .replay import ReplaySource
from .store import Store
from .whatif import Scenario, simulate

ROOT = Path(__file__).resolve().parent.parent
REPLAYS = ROOT / "data"
HISTORY_LIMIT = 24 * 200

SCENARIOS = {
    "normal": dict(label="Normal operation", steps=[]),
    "high_load": dict(label="Normal operation, high load", steps=[(3, "conditions", dict(load_mult=1.35, ambient_offset=4))]),
    "cooling_low_load": dict(label="Cooling fault at low load", steps=[
        (0, "conditions", dict(load_mult=.7)), (4, "sudden", dict(component="cooling", amount=.4))]),
    "slow_winding": dict(label="Slow degradation: winding hot spot", steps=[(4, "degrade", dict(component="winding", days=45))]),
    "slow_insulation": dict(label="Slow degradation: insulation ageing", steps=[(4, "degrade", dict(component="insulation", days=45))]),
    "loose_core": dict(label="Slow degradation: loose core", steps=[(4, "degrade", dict(component="core", days=40))]),
    "oil_leak": dict(label="Slow degradation: oil leak", steps=[(4, "degrade", dict(component="oil", days=40))]),
    "sensor_stuck": dict(label="Stuck and missing sensors", steps=[
        (3, "sensor", dict(sensor="winding_temp", mode="stuck")), (6, "sensor", dict(sensor="h2", mode="dropout"))]),
    "sensor_drift": dict(label="Drifting sensor", steps=[(3, "sensor", dict(sensor="top_oil", mode="drift"))]),
    "phase_imbalance_moderate": dict(label="Phase imbalance: moderate (phase B)", steps=[
        (2, "imbalance", dict(phase="B", severity="moderate"))]),
    "phase_imbalance_severe": dict(label="Phase imbalance: severe (phase B)", steps=[
        (2, "imbalance", dict(phase="B", severity="severe"))]),
}


class EngineError(ValueError):
    pass


class Engine:
    def __init__(self, db=":memory:", seed=42):
        self.lock = threading.RLock()
        self.model = Model()
        self.store = Store(db)
        self.speed = 48                                 # ticks per second (48 = 12 h of asset time)
        self.reset("normal", seed)

    # ---- run control -------------------------------------------------------
    def reset(self, scenario="normal", seed=42, source=None):
        with self.lock:
            if scenario not in SCENARIOS:
                raise EngineError("unknown scenario")
            if source is None:
                self.source = Plant(seed)
                healthy = run(self.source, 21)
            else:
                self.source, healthy = source, source.commissioning()
            self.live = isinstance(self.source, Plant)
            self.scenario, self.seed = scenario if self.live else source.name, seed
            self.steps = list(SCENARIOS[scenario]["steps"]) if self.live else []
            self.twin = Twin(self.model, seed=seed).commission(healthy)
            self.t0 = self.twin.t_h
            self.ticks = 0
            self.running, self.finished = False, None
            self.history, self.pending_rows = [], []
            self.seen_events = 0
            self.recommendation, self.rec_id, self.decided = None, 0, None
            self.work_orders, self.rejected = [], None
            self.forecast = self.twin.forecast()
            self.first_alert = None
            self.last_truth = None
            self.last_ctx = self.twin.last_ctx
            self.version = getattr(self, "version", 0) + 1
            self.store.new_run(self.scenario, seed, self.t0)
            self._flush_events()
            self.tick()

    def load_replay(self, name=None, text=None):
        if text is None:
            path = (REPLAYS / Path(name or "").name)
            if path.suffix != ".csv" or not path.is_file():
                raise EngineError("replay file not found")
            text = path.read_text()
        try:
            src = ReplaySource(text, f"replay: {Path(name or 'upload').stem}")
        except ValueError as e:
            raise EngineError(str(e)) from None
        self.reset("normal", 0, src)

    def control(self, action, speed=None, scenario="normal", seed=42, file=None):
        if action == "start":
            self.running = not self.finished
        elif action == "pause":
            self.running = False
        elif action == "step":
            for _ in range(4):
                self.tick()
        elif action == "speed":
            self.speed = int(np.clip(speed or self.speed, 1, 384))
        elif action == "reset":
            self.reset(scenario, int(np.clip(seed, 0, 10 ** 6)))
        elif action == "replay":
            self.load_replay(file)
        else:
            raise EngineError("unknown action")

    @property
    def day(self):
        return (self.twin.t_h - self.t0) / 24

    # ---- one reading ----------------------------------------------------------
    def tick(self):
        with self.lock:
            if self.finished:
                return False
            for step in [s for s in self.steps if s[0] <= self.day]:
                self.steps.remove(step)
                self.inject(step[1], **step[2])
            for o in [o for o in self.work_orders if o["due"] <= self.twin.t_h]:
                self.work_orders.remove(o)
                self._perform(o)
            rd = self.source.step()
            if rd is None:
                self.running, self.finished = False, "End of recording"
                return False
            self.twin.step(rd)
            self.ticks += 1
            self.pending_rows.append((rd.t_h, *(None if not np.isfinite(v) else float(v)
                                                for v in (*rd.context, *rd.sensors))))
            self.last_truth = truth = self.source.truth()       # evaluation view only
            alert_changed = self._flush_events()
            if self.ticks % 4 == 1:
                self.forecast = self.twin.forecast(horizons=(7, 14, 30), n=400)
                self._record(truth)
            if self.twin.alert and self.first_alert is None:
                self.first_alert = self.twin.t_h
            if self.ticks % TICKS_PER_DAY == 1 or alert_changed:
                self._recommend()
            if truth and truth["failed"]:
                self.running = False
                name = COMPONENT_NAMES[truth["failed"]]
                lead = f"The twin warned {(self.twin.t_h - self.first_alert) / 24:.1f} days earlier" \
                    if self.first_alert else "The twin gave no warning"
                self.finished = f"{name} failed on day {self.day:.1f}. {lead}."
                self._event("critical", truth["failed"], self.finished)
            if len(self.pending_rows) >= 96 or self.finished:
                self.flush()
            return True

    def flush(self):
        with self.lock:
            self.store.telemetry(self.pending_rows)
            self.pending_rows = []
            self.store.commit()

    def _event(self, level, component, text, factors=None):
        self.twin.log(level, component, text, factors)
        self._flush_events()

    def _flush_events(self):
        new = self.twin.events[self.seen_events:]
        self.seen_events = len(self.twin.events)
        for e in new:
            self.store.event(e)
        return any(e["level"] in ("warning", "serious", "critical", "sensor") for e in new)

    def _record(self, truth):
        t = self.twin
        nan = lambda v: None if not np.isfinite(v) else round(float(v), 4)
        row = dict(d=round(self.day, 3), y=[nan(v) for v in t.y], x=[nan(v) for v in t.expected],
                   v=[nan(v) for v in t.virtual], c=[nan(v) for v in t.ctx], s=round(float(t.score), 3),
                   h=[round(v, 2) for v in t.health().values()],
                   sd=[round(100 * float(v), 2) for v in t.damage_sd],
                   rul=[round(v, 1) for v in self.forecast["rul"]], p=round(self.forecast["p_fail"][14], 4))
        if truth:
            row["th"] = [round(100 * (1 - float(v)), 2) for v in truth["damage"]]
            row["ths"] = nan(truth["hotspot"])
        self.history.append(row)
        if len(self.history) > HISTORY_LIMIT:
            self.history.pop(0)

    # ---- recommendations and engineer decisions ---------------------------------
    def days_since_service(self):
        last = max((m["t_h"] for m in self.store.rows("maintenance")), default=None)
        return None if last is None else (self.twin.t_h - last) / 24

    def _recommend(self):
        rec = planner.recommend(self.twin, self.days_since_service())
        old = self.recommendation
        key = lambda r: (r["action"], r["component"], r["load"], r["day"])
        if old is None or key(old) != key(rec):
            self.rec_id += 1
            self.decided = None
        rec["id"] = self.rec_id
        # an open work order, or a rejection of the same advice, stops repeat prompts
        rec["status"] = (self.decided or ("scheduled" if any(o["component"] == rec["component"] for o in self.work_orders)
                                          else "rejected earlier" if self.rejected == key(rec)[:2]
                                          else "open" if rec["action"] != "continue" else "none"))
        self.recommendation = rec

    def decide(self, rec_id, decision, engineer, note="", action=None, day=None, load=None):
        with self.lock:
            rec = self.recommendation
            if rec["id"] != rec_id:
                raise EngineError("this recommendation has been replaced by a newer one; review it again")
            if rec["status"] not in ("open", "rejected earlier"):
                raise EngineError("nothing to decide")
            if decision not in ("approve", "reject", "modify"):
                raise EngineError("decision must be approve, reject or modify")
            if not engineer.strip():
                raise EngineError("engineer name is required for the log")
            final = dict(action=rec["action"], component=rec["component"], day=rec["day"], load=rec["load"])
            if decision == "modify":
                final |= dict(action=action or final["action"], day=final["day"] if day is None else day,
                              load=final["load"] if load is None else load)
                if final["action"] not in ("continue", "inspect", "reduce_load", "maintain"):
                    raise EngineError("unknown action")
                if not .3 <= final["load"] <= 1.2 or not 0 <= (final["day"] or 0) <= 120:
                    raise EngineError("day must be 0-120 and load 0.3-1.2")
            if decision == "reject":
                self.rejected = (rec["action"], rec["component"])
                self.decided = "rejected"
            else:
                self.rejected, self.decided = None, "approved" if decision == "approve" else "modified"
                if final["action"] in ("maintain", "inspect"):
                    self.work_orders.append(dict(component=final["component"], kind=final["action"],
                                                 due=self.twin.t_h + 24 * (final["day"] or 0)))
                if final["load"] < 1 and self.live:
                    self.source.load_mult *= final["load"]
                    self.load_limited = final["load"]
            self.store.decision(self.twin.t_h, {k: rec[k] for k in ("action", "title", "component", "day", "load")},
                                decision, engineer.strip()[:80], note[:500], final)
            self._event("info", rec["component"], f"{engineer.strip()[:80]}: {decision} - {rec['title']}")
            self.store.commit()
            rec["status"] = self.decided

    def _perform(self, order):
        c = order["component"]
        if order["kind"] == "maintain" and c in COMPONENTS:
            if self.live:
                self.source.repair(c)
                if getattr(self, "load_limited", None):         # lift the temporary limit
                    self.source.load_mult /= self.load_limited
                    self.load_limited = None
            self.twin.maintenance_done(c)
            self.store.maintenance(self.twin.t_h, c, "repair", "Repaired after approved recommendation")
        elif c == "sensors" and self.live:
            for s in [s for s, v in self.twin.sensor_state.items() if v["status"] != "ok"]:
                self.source.fix_sensor(s)
            self.store.maintenance(self.twin.t_h, "sensors", "repair", "Faulty sensor replaced")
            self._event("info", "sensors", "Faulty sensor replaced")
        else:
            self.store.maintenance(self.twin.t_h, c or "all", "inspection", "Inspection completed")
            self._event("info", c, "Inspection completed")
        self.decided = None
        self._recommend()

    # ---- judge / tester controls --------------------------------------------------
    def inject(self, kind, **a):
        with self.lock:
            if not self.live:
                raise EngineError("faults can only be injected into the simulator, not into a recording")
            p = self.source
            if kind in ("degrade", "sudden") and a.get("component") not in COMPONENTS:
                raise EngineError("unknown component")
            if kind == "degrade":
                p.degrade(a["component"], float(np.clip(a.get("days", 45), 3, 365)))
            elif kind == "sudden":
                p.damage(a["component"], float(np.clip(a.get("amount", .4), .05, .9)))
            elif kind == "sensor":
                if a.get("sensor") not in SENSORS or a.get("mode") not in SENSOR_FAULTS + ("repair",):
                    raise EngineError("unknown sensor or fault")
                p.fix_sensor(a["sensor"]) if a["mode"] == "repair" else p.fault_sensor(a["sensor"], a["mode"], 15.0)
            elif kind == "conditions":
                if "load_mult" in a:
                    p.load_mult = float(np.clip(a["load_mult"], .2, 1.6))
                if "ambient_offset" in a:
                    p.ambient_offset = float(np.clip(a["ambient_offset"], -15, 15))
                if "rain" in a:
                    p.force_rain = bool(a["rain"])
            elif kind == "imbalance":
                try:
                    p.set_phase_imbalance(phase=a.get("phase", "B"), severity=a.get("severity", "moderate"))
                except ValueError as e:
                    raise EngineError(str(e)) from None
            else:
                raise EngineError("unknown injection")

    # ---- three-phase measurements for the agent layer -------------------------------
    def phase_state(self):
        """Current per-phase currents, voltages and unbalance. None for recordings without phase data."""
        with self.lock:
            fn = getattr(self.source, "phase_reading", None)
            return fn() if callable(fn) else None

    # ---- what-if --------------------------------------------------------------------
    def whatif(self, scenarios, check_truth=False):
        """Compare scenarios. Works on sampled copies of the belief; the live twin is untouched."""
        out = []
        with self.lock:
            for s in scenarios:
                try:
                    r = simulate(self.twin, Scenario(**s))
                except (TypeError, ValueError) as e:
                    raise EngineError(str(e)) from None
                r.pop("fail_samples")
                out.append(r)
            clone = self.source.clone() if check_truth and self.live else None
        if clone:
            for r in out:
                r["truth"] = self._live_out(clone.clone(), r["scenario"])
        return out

    @staticmethod
    def _live_out(p, s):
        """Evaluation only: let a copy of the simulated asset live the scenario."""
        p.load_mult *= s["load_mult"]
        p.ambient_offset += s["ambient_offset"]
        p.force_rain = p.force_rain or s["heavy_rain"]
        for c, v in s["extra_damage"].items():
            i = COMPONENTS.index(c)
            p.d[i] = np.clip(p.d[i] + v, 0, .999)
        t, h, start, repaired = [], [], p.t_h, False
        for k in range(int(s["horizon_days"] * TICKS_PER_DAY) + 1):
            day = k * DT_H / 24
            if s["maintain"] and not repaired and day >= s["maintain_day"] and not p.failed:
                p.repair(s["maintain"])
                repaired = True
            if k % 12 == 0:
                t.append(day), h.append(round(100 * (1 - float(p.d.max())), 2))
            if p.failed:
                break
            p.step()
        return dict(t=t, health=h, failed_day=(p.fail_t - start) / 24 if p.failed else None)

    # ---- views -------------------------------------------------------------------------
    def meta(self):
        return dict(
            asset="5 MVA oil-cooled distribution transformer (simulated)", age_years=OPERATING_AGE_YEARS,
            components=[dict(id=c, name=COMPONENT_NAMES[c], mode=FAILURE_MODES[c]) for c in COMPONENTS],
            sensors=[dict(id=s, label=SENSORS[s][0], unit=SENSORS[s][1], component=SENSORS[s][2]) for s in SENSOR_NAMES],
            context=[dict(id=c, label=CONTEXT_INFO[c][0], unit=CONTEXT_INFO[c][1]) for c in CONTEXT],
            edges=[dict(cause=a, effect=b, why=w) for a, b, w in EDGES],
            scenarios=[dict(id=k, label=v["label"]) for k, v in SCENARIOS.items()],
            sensor_faults=list(SENSOR_FAULTS), replays=sorted(p.name for p in REPLAYS.glob("*.csv")))

    def snapshot(self):
        with self.lock:
            t = self.twin
            num = lambda v: None if not np.isfinite(v) else float(v)
            top = t.alert["component"] if t.alert else None
            flagged = [c for c, f in zip(COMPONENTS, t.degrading()) if f] if t.alert else []
            truth = self.last_truth
            return dict(
                version=self.version, day=self.day, hour=t.t_h % 24, running=self.running, speed=self.speed,
                scenario=self.scenario, live=self.live, finished=self.finished,
                conditions=dict(load_mult=self.source.load_mult, ambient_offset=self.source.ambient_offset,
                                rain=self.source.force_rain) if self.live else None,
                context={c: num(v) for c, v in zip(CONTEXT, t.ctx)}, context_bad=t.ctx_bad,
                sensors=[dict(id=s, value=num(t.y[j]), expected=num(t.expected[j]), twin=num(t.virtual[j]),
                              z=num(t.e[j] / t.sigma_e[j]), status=t.sensor_state[s]["status"])
                         for j, s in enumerate(SENSOR_NAMES)],
                components=[dict(id=c, health=100 * (1 - min(float(t.damage[i]), 1)), sd=100 * float(t.damage_sd[i]),
                                 level=t.level[c], prob=t.probs[c], rul=self.forecast["rul_component"][c],
                                 p14=self.forecast["p_fail_component"][c][14]) for i, c in enumerate(COMPONENTS)],
                alert=dict(component=top, day=(t.alert["t_h"] - self.t0) / 24, contributions=t.contributions(top),
                           paths=t.causal_paths()) if t.alert else None,
                affected=flagged, score=float(t.score), forecast=self.forecast, confidence=t.confidence(),
                hotspot=float(getattr(t, "hotspot", np.nan)), recommendation=self.recommendation,
                work_orders=[dict(component=o["component"], kind=o["kind"], in_days=(o["due"] - t.t_h) / 24)
                             for o in self.work_orders],
                events=[dict(e, day=(e["t_h"] - self.t0) / 24) for e in t.events[-60:]][::-1],
                truth=dict(health=[100 * (1 - float(v)) for v in truth["damage"]], hotspot=num(truth["hotspot"]))
                if truth else None)

    def update_since(self, version, day):
        """Snapshot plus the history rows a viewer has not seen yet."""
        with self.lock:
            snap = self.snapshot()
            if snap["version"] != version:
                day, snap["reset"] = -1.0, True
            snap["history"] = [r for r in self.history if r["d"] > day]
            return snap, snap["version"], snap["history"][-1]["d"] if snap["history"] else day

    def records(self):
        with self.lock:
            rel = lambda rows: [dict(r, day=(r["t_h"] - self.t0) / 24) for r in rows]
            return dict(maintenance=rel(self.store.rows("maintenance")), decisions=rel(self.store.rows("decisions")))
