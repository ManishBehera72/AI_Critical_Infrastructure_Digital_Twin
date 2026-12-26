"""Measure the twin on unseen units (seeds >= 20000) and write docs/results.json.

    python scripts/evaluate.py            full evaluation
    python scripts/evaluate.py --quick    small smoke run, does not overwrite results
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from twin import asset
from twin.asset import COMPONENTS, SENSOR_NAMES
from twin.pipeline import Model, Twin
from twin.planner import failure_cost, recommend
from twin.plant import SENSOR_FAULTS, Plant, run
from twin.whatif import Scenario, simulate

DAY = 96
_model = None


def model():
    global _model
    _model = _model or Model()
    return _model


def start(seed, **kw):
    p = Plant(seed)
    return p, Twin(model(), **kw).commission(run(p, 21))


# Conventional alarm for comparison: fixed limits at each sensor's 99.9 % level in the unit's
# own commissioning data, plus the same 6 h persistence rule.
class FixedLimits:
    def __init__(self, readings):
        y = np.array([r.sensors for r in readings])
        span = y.max(0) - y.min(0)
        self.hi, self.lo = np.quantile(y, .999, 0) + .1 * span, np.quantile(y, .001, 0) - .1 * span
        self.n, self.t = 0, None

    def step(self, rd):
        bad = np.nansum((rd.sensors > self.hi) | (rd.sensors < self.lo)) > 0
        self.n = self.n + 1 if bad else 0
        if self.n >= 24 and self.t is None:
            self.t = rd.t_h


def monitor(job):
    """One detection episode: healthy, component fault, or sensor fault, under changing load and weather."""
    kind, seed, what, variant = job
    rng = np.random.default_rng(seed)
    p = Plant(seed)
    com = run(p, 21)
    kw = dict(full={}, no_checks=dict(sensor_checks=False), filter_only=dict(use_forest=False, use_classifier=False))
    tw = Twin(model(), **kw[variant]).commission(com)
    fixed = FixedLimits(com)
    onset_day = float(rng.uniform(4, 10))
    onset = p.t_h + onset_day * 24
    ttf = float(rng.uniform(15, 75))
    limit = 30 if kind != "asset" else 75
    injected, rows, lat, werr, topw, sensor_iso = False, [], [], [], [], None
    alert_ticks = false_ticks = healthy_ticks = 0
    diag_at_alert = d_at_alert = first = None
    for t in range(int(limit * DAY)):
        if t % (3 * DAY) == 0:              # operating changes that must NOT raise alarms
            p.load_mult, p.ambient_offset = rng.uniform(.7, 1.3), rng.uniform(-5, 6)
        if not injected and p.t_h >= onset:
            injected = True
            if kind == "asset":
                p.degrade(what, ttf)
            elif kind == "sensor":
                p.fault_sensor(*what, magnitude=float(rng.uniform(10, 20)))
        rd = p.step()
        a = time.perf_counter()
        tw.step(rd)
        lat.append(time.perf_counter() - a)
        fixed.step(rd)
        werr.append(tw.hotspot - p.hotspot)
        on = tw.alert is not None
        if not (kind == "asset" and injected):
            healthy_ticks += 1
            false_ticks += on
        if on and first is None:
            first, diag_at_alert, d_at_alert = p.t_h, tw.alert["component"], float(p.d.max())
        if kind == "sensor" and injected and sensor_iso is None and tw.isolated.any():
            sensor_iso = (p.t_h - onset, SENSOR_NAMES[int(np.flatnonzero(tw.isolated)[0])])
        if kind == "asset" and injected and t % 48 == 0:
            i = COMPONENTS.index(what)
            f = tw.forecast(n=300)
            rows.append([p.t_h, p.d[i], tw.damage[i], *f["rul"], f["p_fail"][7], f["p_fail"][14],
                         float(np.abs(tw.damage - p.d).mean()), float(COMPONENTS[int(np.argmax(
                             [tw.probs[c] for c in COMPONENTS]))] == what), float(on)])
        if p.failed:
            break
    return dict(kind=kind, seed=seed, what=what, variant=variant, onset=onset, first=first, diag=diag_at_alert,
                d_at_alert=d_at_alert, fail_t=p.fail_t if p.failed else None, rows=rows, iso=sensor_iso,
                healthy_ticks=healthy_ticks, false_ticks=false_ticks, fixed=fixed.t,
                lat=[float(np.quantile(lat, q)) for q in (.5, .99, 1)], hs_rmse=float(np.sqrt(np.mean(np.square(werr)))),
                false_isolation=bool(kind != "sensor" and tw.isolated.any()))


def whatif_case(seed):
    """Forecast three futures at mid-degradation, then let the real plant live each one."""
    rng = np.random.default_rng(seed)
    p, tw = start(seed, use_forest=False)
    comp = COMPONENTS[seed % 5]
    p.degrade(comp, float(rng.uniform(25, 60)))
    while p.d.max() < rng.uniform(.3, .5):
        tw.step(p.step())
    i, out = COMPONENTS.index(comp), []
    for sc in (Scenario("as now", horizon_days=14), Scenario("load +25%", load_mult=1.25, ambient_offset=4, horizon_days=14),
               Scenario("load -30%", load_mult=.7, horizon_days=14)):
        r = simulate(tw, sc)
        q = p.clone()
        q.load_mult, q.ambient_offset = sc.load_mult, sc.ambient_offset
        for _ in range(14 * DAY):
            q.step()
            if q.failed:
                break
        out.append(dict(name=sc.name, comp=comp, pred=r["health"][-1], true=float(100 * (1 - q.d.max())),
                        p_fail=r["p_fail"], failed=bool(q.failed), ms=r["ms"]))
    return out


def policy_case(job):
    """120 days with one developing fault. Same unit and fault under each maintenance policy."""
    seed, policy = job
    rng = np.random.default_rng(seed)
    comp = COMPONENTS[seed % 5]
    onset, ttf = float(rng.uniform(5, 35)), float(rng.uniform(25, 70))
    p = Plant(seed)
    com = run(p, 21)
    tw = Twin(model(), use_forest=False).commission(com) if policy == "twin" else None
    fixed = FixedLimits(com)
    cost, down, plan, done, t0 = 0., 0., None, False, p.t_h

    def fix(c):
        nonlocal cost, down
        cost += asset.COSTS[c]["repair"] + asset.COSTS[c]["outage_h"] * asset.OUTAGE_COST_PER_H
        down += asset.COSTS[c]["outage_h"]
        p.repair(c)
    for t in range(120 * DAY):
        day = t / DAY
        if not done and day >= onset:
            p.degrade(comp, ttf)
            done = True
        rd = p.step()
        if p.failed:
            c = p.failed
            cost += failure_cost(c)
            return dict(policy=policy, cost=cost, down=down + asset.UNPLANNED_OUTAGE_H, failed=True)
        if policy == "calendar" and t and t % (45 * DAY) == 0:      # inspection finds damage above 25 %
            cost += asset.INSPECTION_COST
            for i in np.flatnonzero(p.d > .25):
                fix(COMPONENTS[i])
        if policy == "fixed limits" and not plan:
            fixed.step(rd)
            if fixed.t:                                             # alarm, then inspection and repair
                worst = COMPONENTS[int(p.d.argmax())]
                plan = (day + asset.COSTS[worst]["lead_days"], worst)
                cost += asset.INSPECTION_COST
        if policy == "twin":
            tw.step(rd)
            if tw.alert and t % DAY == 0:
                rec = recommend(tw)
                if rec["action"] == "maintain":
                    plan = plan if plan and plan[0] <= day + rec["day"] and plan[1] == rec["component"] else (
                        day + rec["day"], rec["component"])
                    p.load_mult = rec["load"]
                    cost += (1 - rec["load"]) * asset.CURTAIL_COST_PER_DAY
        if plan and day >= plan[0]:
            fix(plan[1])
            if tw:
                tw.maintenance_done(plan[1])
            p.load_mult, plan = 1.0, None
            fixed.n, fixed.t = 0, None
    return dict(policy=policy, cost=cost, down=down, failed=False)


def summarise(R):
    asset_runs = [r for r in R if r["kind"] == "asset"]
    healthy = [r for r in R if r["kind"] == "healthy"]
    sensor = [r for r in R if r["kind"] == "sensor"]
    tp = sum(r["first"] is not None and r["first"] >= r["onset"] for r in asset_runs)
    fp = sum(r["first"] is not None for r in healthy + sensor) + sum(
        r["first"] is not None and r["first"] < r["onset"] for r in asset_runs)
    fn = len(asset_runs) - tp
    prec, rec = tp / max(tp + fp, 1), tp / max(len(asset_runs), 1)
    good = [r for r in asset_runs if r["first"] and r["first"] >= r["onset"]]
    failed = [r for r in asset_runs if r["fail_t"]]
    return dict(
        episodes=dict(asset=len(asset_runs), healthy=len(healthy), sensor=len(sensor)),
        precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), missed=fn, false_alarm_episodes=fp,
        false_alarm_time=sum(r["false_ticks"] for r in R) / max(sum(r["healthy_ticks"] for r in R), 1),
        detection_days=float(np.median([(r["first"] - r["onset"]) / 24 for r in good])),
        damage_at_alert=float(np.median([r["d_at_alert"] for r in good])),
        localisation=float(np.mean([r["diag"] == r["what"] for r in good])),
        failures=len(failed), warned=float(np.mean([r["first"] is not None and r["first"] < r["fail_t"] for r in failed])),
        lead_days=[float(v) for v in np.quantile([(r["fail_t"] - r["first"]) / 24 for r in failed if r["first"]], [.1, .5, .9])])


def prediction(R):
    rel, half, rul80, bias, state, p_all, y_all, loc = [], [], [], [], [], {7: [], 14: []}, {7: [], 14: []}, []
    curve = {b: [] for b in range(10)}
    for r in R:
        if r["kind"] != "asset" or not r["fail_t"]:
            continue
        T = r["fail_t"] - r["onset"]
        rows = np.array(r["rows"])
        true = (r["fail_t"] - rows[:, 0]) / 24
        frac = (rows[:, 0] - r["onset"]) / T
        state += list(np.abs(rows[:, 1] - rows[:, 2]))
        loc += list(rows[rows[:, 10] > 0, 9])
        i = int(np.argmin(np.abs(frac - .5)))
        half.append((rows[i, 4] - true[i]) / true[i])
        for f, t, q in zip(frac, true, rows[:, 3:6]):
            if f > .25 and t > .5:
                rul80.append(q[0] <= t <= q[2])
                rel.append(abs(q[1] - t) / max(t, 1e-9))
                curve[min(int(f * 10), 9)].append(abs(q[1] - t))
        for j, H in ((6, 7), (7, 14)):
            p_all[H] += list(rows[:, j])
            y_all[H] += list(true <= H)
    out = dict(rul_error_half_median=float(np.median(np.abs(half))),
               rul_half_within_20=float(np.mean(np.abs(half) <= .2)), rul_half_bias=float(np.median(half)),
               rul_interval80_coverage=float(np.mean(rul80)), damage_mae=float(np.mean(state)),
               localisation_all=float(np.mean(loc)),
               rul_mae_by_life={f"{10*b}-{10*b+10}%": float(np.mean(v)) for b, v in curve.items() if v})
    for H in (7, 14):
        p, y = np.array(p_all[H]), np.array(y_all[H], float)
        bins = np.minimum((p * 5).astype(int), 4)
        rel_bins = [dict(predicted=float(p[bins == b].mean()), observed=float(y[bins == b].mean()),
                         n=int((bins == b).sum())) for b in range(5) if (bins == b).any()]
        out[f"brier_{H}d"] = float(np.mean((p - y) ** 2))
        out[f"brier_{H}d_no_skill"] = float(y.mean() * (1 - y.mean()))
        out[f"ece_{H}d"] = float(sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in rel_bins) / len(p))
        out[f"reliability_{H}d"] = rel_bins
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed-base", type=int, default=20000, help="9000 was used while tuning; 20000 is the held-out set")
    ap.add_argument("--scale", type=int, default=10, help="10 = 50 fault, 30 healthy and 40 sensor episodes")
    a = ap.parse_args()
    k, base = (1 if a.quick else a.scale), a.seed_base
    t0 = time.time()
    jobs = [("asset", base + i, COMPONENTS[i % 5], "full") for i in range(5 * k)]
    jobs += [("healthy", base + 200 + i, None, "full") for i in range(3 * k)]
    sens = [(SENSOR_NAMES[i % 12], SENSOR_FAULTS[(i + i // 12) % 5]) for i in range(4 * k)]
    jobs += [("sensor", base + 300 + i, s, "full") for i, s in enumerate(sens)]
    abl = [("sensor", base + 300 + i, s, "no_checks") for i, s in enumerate(sens[:2 * k])]
    abl += [("asset", base + i, COMPONENTS[i % 5], "filter_only") for i in range(2 * k)]
    abl += [("healthy", base + 200 + i, None, "filter_only") for i in range(k)]
    pol = [(base + 500 + i, q) for i in range(2 * k) for q in ("run to failure", "calendar", "fixed limits", "twin")]
    with ProcessPoolExecutor() as pool:
        fm = [pool.submit(monitor, j) for j in jobs + abl]
        fw = [pool.submit(whatif_case, base + 400 + i) for i in range(2 * k)]
        fp = [pool.submit(policy_case, j) for j in pol]
        R, W, P = [f.result() for f in fm], [f.result() for f in fw], [f.result() for f in fp]
    full = [r for r in R if r["variant"] == "full"]
    sf = [r for r in full if r["kind"] == "sensor"]
    det = summarise(full)
    fx = [dict(r, first=r["fixed"], diag=None) for r in full]
    fixed = summarise(fx)
    flat = [x for w in W for x in w]
    pairs = [(w[1]["pred"][1] - w[2]["pred"][1], w[1]["true"] - w[2]["true"]) for w in W]
    res = dict(
        generated_by="scripts/evaluate.py", quick=a.quick, seeds=f"{base}-{base+599} (training 1000-2099, tuning 9000-9599)",
        machine=f"{os.cpu_count()} vCPU, Python {platform.python_version()}", data="synthetic simulator data only",
        detection=det, prediction=prediction(full),
        fixed_limits={k: fixed[k] for k in ("precision", "recall", "f1", "false_alarm_episodes", "detection_days")},
        sensors=dict(
            episodes=len(sf), detected=float(np.mean([r["iso"] is not None for r in sf])),
            correct_sensor=float(np.mean([r["iso"] is not None and r["iso"][1] == r["what"][0] for r in sf])),
            mistaken_for_asset_fault=float(np.mean([r["first"] is not None for r in sf])),
            without_sensor_checks=float(np.mean([r["first"] is not None for r in R if r["variant"] == "no_checks"])),
            median_hours=float(np.median([r["iso"][0] for r in sf if r["iso"]])),
            good_sensor_wrongly_excluded=float(np.mean([r["false_isolation"] for r in full if r["kind"] != "sensor"])),
            by_mode={m: float(np.mean([r["iso"] is not None for r in sf if r["what"][1] == m])) for m in SENSOR_FAULTS
                     if any(r["what"][1] == m for r in sf)}),
        state=dict(hotspot_rmse=float(np.mean([r["hs_rmse"] for r in full])),
                   update_ms_median=1000 * float(np.median([r["lat"][0] for r in full])),
                   update_ms_p99=1000 * float(np.median([r["lat"][1] for r in full])),
                   update_ms_max=1000 * float(np.max([r["lat"][2] for r in full]))),
        whatif=dict(cases=len(flat), health_mae=float(np.mean([abs(x["pred"][1] - x["true"]) for x in flat])),
                    interval80_coverage=float(np.mean([x["pred"][0] <= x["true"] <= x["pred"][2] for x in flat])),
                    direction_correct=float(np.mean([a <= 0 and b <= 0 or a * b > 0 for a, b in pairs])),
                    ms_median=float(np.median([x["ms"] for x in flat])), ms_max=float(np.max([x["ms"] for x in flat])),
                    by_scenario={n: dict(pred=float(np.mean([x["pred"][1] for x in flat if x["name"] == n])),
                                         true=float(np.mean([x["true"] for x in flat if x["name"] == n])))
                                 for n in ("as now", "load +25%", "load -30%")}),
        policies={q: dict(mean_cost_lakh=float(np.mean([x["cost"] for x in P if x["policy"] == q])),
                          mean_downtime_h=float(np.mean([x["down"] for x in P if x["policy"] == q])),
                          failures=int(sum(x["failed"] for x in P if x["policy"] == q)),
                          runs=sum(x["policy"] == q for x in P))
                  for q in ("run to failure", "calendar", "fixed limits", "twin")},
        ablation=dict(filter_only={k: v for k, v in summarise([r for r in R if r["variant"] == "filter_only"]).items()
                                   if k in ("precision", "recall", "f1", "detection_days", "localisation")},
                      full_same_runs={k: v for k, v in summarise(
                          [r for r in full if (r["kind"], r["seed"]) in {(q["kind"], q["seed"]) for q in R if q["variant"] == "filter_only"}]).items()
                          if k in ("precision", "recall", "f1", "detection_days", "localisation")}))
    text = json.dumps(res, indent=1)
    out = a.out or (None if a.quick else Path(__file__).resolve().parent.parent / "docs" / "results.json")
    if out:
        Path(out).write_text(text)
    print(text)
    print(f"{len(R)+len(W)+len(P)} runs in {time.time()-t0:.0f}s", file=sys.stderr)
    bad = [(r["kind"], r["seed"], r["what"], r["variant"], r["first"] and round((r["first"] - r["onset"]) / 24, 1), r["diag"], r["iso"])
           for r in full if (r["kind"] == "asset") != (r["first"] is not None) or r["false_isolation"]
           or (r["kind"] == "asset" and r["diag"] != r["what"]) or (r["kind"] == "sensor" and not r["iso"])]
    print("errors to review:", *bad, sep="\n  ", file=sys.stderr)


if __name__ == "__main__":
    main()
