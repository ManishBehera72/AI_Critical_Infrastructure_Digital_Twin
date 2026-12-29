"""Maintenance decision: continue, inspect, reduce load, or maintain - and when (FR-15).

Expected cost = failure + repair + outage + load shed + expediting, in ₹ lakh.
Failure probabilities come from the what-if engine. Cost inputs are illustrative
assumptions in `asset.COSTS`.
"""
import numpy as np

from . import asset
from .asset import COMPONENT_NAMES, COMPONENTS, COSTS, FAILURE_MODES
from .whatif import Scenario, simulate

HORIZON = 45
LOADS = (1.0, .85, .7)
DAYS = (0, 1, 2, 3, 5, 7, 10, 14, 21, 30)


def failure_cost(c):
    return COSTS[c]["failure"] + asset.UNPLANNED_OUTAGE_H * asset.UNPLANNED_COST_PER_H


def evaluate(fail, target, day, load, horizon=HORIZON):
    """Expected cost and failure probability of one option, from sampled failure times (days)."""
    own = COMPONENTS.index(target)
    times = fail.copy()
    if day is not None:                     # after the repair this component no longer fails
        times[own] = np.where(times[own] > day, np.inf, times[own])
    first, which = times.min(0), times.argmin(0)
    failed = first <= horizon
    cost = np.where(failed, np.array([failure_cost(c) for c in COMPONENTS])[which], 0.0)
    shed_days = horizon if day is None else day
    fixed = (1 - load) * asset.CURTAIL_COST_PER_DAY * shed_days
    if day is not None:
        c = COSTS[target]
        reached = ~(first <= day)
        cost = cost + reached * (c["repair"] + c["outage_h"] * asset.OUTAGE_COST_PER_H
                                 + (asset.EXPEDITE_COST if day < asset.PLANNING_WINDOW_DAYS else 0))
    return float(cost.mean() + fixed), float(failed.mean())


def recommend(twin, days_since_service=None):
    flagged = [c for c, f in zip(COMPONENTS, twin.degrading()) if f]
    bad_sensors = [s for s, v in twin.sensor_state.items() if v["status"] != "ok"]
    forecast = twin.forecast()
    out = dict(t_h=twin.t_h, component=None, load=1.0, day=None, options=[], confidence=twin.confidence(),
               p_fail_30=forecast["p_fail"][30], rul=forecast["rul"])
    if not flagged or twin.alert is None:
        overdue = days_since_service is not None and days_since_service > asset.SERVICE_INTERVAL_DAYS
        if bad_sensors:
            names = ", ".join(asset.SENSORS[s][0] for s in bad_sensors)
            return out | dict(action="inspect", component="sensors", title="Inspect sensor: " + names, urgency="low",
                              reasons=[f"{names}: reading rejected as unreliable",
                                       "The related signals still agree with a healthy asset"])
        if twin.alert is not None or overdue:
            why = ("Abnormal behaviour persists but no component is clearly degrading" if twin.alert
                   else f"Last service was {days_since_service:.0f} days ago")
            return out | dict(action="inspect", title="Inspect at the next opportunity", urgency="low", reasons=[why])
        return out | dict(action="continue", title="Continue normal operation", urgency="none",
                          reasons=["All signals match the behaviour expected for this load and weather",
                                   f"Failure probability in 30 days is {100*forecast['p_fail'][30]:.0f}%"])

    target = min(flagged, key=lambda c: forecast["rul_component"][c][1])
    lead = COSTS[target]["lead_days"]
    fails = {l: simulate(twin, Scenario(load_mult=l, horizon_days=HORIZON), n=250)["fail_samples"] for l in LOADS}
    options = []
    for l in LOADS:
        for day in (None, *DAYS):
            if day is not None and day < lead:
                continue                    # crew and parts are not available earlier
            cost, p = evaluate(fails[l], target, day, l)
            options.append(dict(load=l, day=day, cost=cost, p_fail=p,
                                feasible=p <= asset.MAX_ACCEPTED_FAILURE_PROB))
    pool = [o for o in options if o["feasible"]] or [min(options, key=lambda o: o["p_fail"])]
    best = min(pool, key=lambda o: o["cost"])
    wait = next(o for o in options if o["load"] == 1 and o["day"] is None)
    name, i = COMPONENT_NAMES[target], COMPONENTS.index(target)
    d, rul = twin.damage[i], forecast["rul_component"][target]

    if best["day"] is None and best["load"] == 1:
        action, title, urgency = "inspect", f"Inspect {name.lower()}", "low"
    elif best["day"] is None:
        action, title, urgency = "reduce_load", f"Reduce load to {best['load']:.0%}", "medium"
    else:
        action = "maintain"
        title = f"Repair {name.lower()} in {best['day']:.0f} day{'s' if best['day'] != 1 else ''}"
        if best["load"] < 1:
            title += f", limit load to {best['load']:.0%} until then"
        urgency = "high" if best["day"] <= 3 else "medium"
    reasons = [f"{FAILURE_MODES[target]}: estimated health {100*(1-d):.0f}%",
               f"Remaining life {rul[1]:.0f} days (80% range {rul[0]:.0f} to {rul[2]:.0f})",
               *twin.evidence(target)[:3],
               f"Doing nothing: {wait['p_fail']:.0%} chance of failure in {HORIZON} days, expected cost "
               f"₹{wait['cost']:.1f} lakh. This plan: {best['p_fail']:.0%}, ₹{best['cost']:.1f} lakh"]
    if best["load"] < 1:
        reasons.append("Lower load slows the damage enough to pay for the load shed")
    if not best["feasible"]:
        reasons.append("No option meets the 5% risk limit; this is the lowest-risk choice")
    if bad_sensors:
        reasons.append(f"Confidence is reduced: {len(bad_sensors)} sensor(s) excluded")
    options.sort(key=lambda o: (not o["feasible"], o["cost"]))
    return out | dict(action=action, title=title, urgency=urgency, component=target, load=best["load"],
                      day=best["day"], reasons=reasons, options=options[:8], do_nothing=wait, expected=best)
