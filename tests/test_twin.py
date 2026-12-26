"""Behaviour required by the SRD demo steps and requirements."""
import ast
import inspect

import numpy as np
import pytest

from twin import pipeline, planner, whatif
from twin.asset import COMPONENTS, SENSOR_NAMES
from twin.pipeline import MODEL_DIR, Model, Twin
from twin.plant import Plant, run
from twin.train import fit_forest
from twin.trees import DiagnosisScorer, IsolationScorer
from twin.whatif import Scenario, simulate

MODEL = Model()


def twin_for(seed):
    p = Plant(seed)
    return p, Twin(MODEL).commission(run(p, 21))


def go(p, tw, days):
    for rd in run(p, days):
        tw.step(rd)


@pytest.fixture(scope="module")
def degraded():
    p, tw = twin_for(7001)
    go(p, tw, 3)
    p.degrade("winding", 40)
    early = None
    while p.d.max() < .45:
        go(p, tw, 1)
        early = early or (tw.alert and tw.forecast())
    return p, tw, early


def test_high_load_raises_temperature_but_no_alarm():
    p, tw = twin_for(7002)
    go(p, tw, 3)
    before = tw.hotspot
    p.load_mult, p.ambient_offset = 1.35, 4
    peak = 0
    for rd in run(p, 12):
        tw.step(rd)
        peak = max(peak, tw.hotspot)
        assert tw.alert is None
    assert peak > before + 10


def test_cooling_fault_at_low_load_is_found():
    p, tw = twin_for(7003)
    p.load_mult = .6
    go(p, tw, 3)
    p.damage("cooling", .4)
    go(p, tw, 4)
    assert tw.alert["component"] == "cooling"
    assert tw.level["cooling"] != "good"
    assert tw.contributions("cooling")


def test_degradation_is_tracked_and_rul_falls(degraded):
    p, tw, early = degraded
    i = COMPONENTS.index("winding")
    assert tw.alert["component"] == "winding"
    assert abs(tw.damage[i] - p.d[i]) < .12
    late = tw.forecast()
    assert late["rul"][1] < early["rul"][1]
    assert late["p_fail"][30] > early["p_fail"][30]
    assert late["rul"][0] < late["rul"][1] < late["rul"][2]


@pytest.mark.parametrize("sensor,mode", [("winding_temp", "stuck"), ("h2", "dropout"), ("top_oil", "bias"),
                                         ("vibration", "noise")])
def test_sensor_fault_is_not_reported_as_asset_fault(sensor, mode):
    p, tw = twin_for(7004)
    go(p, tw, 2)
    p.fault_sensor(sensor, mode, 15)
    go(p, tw, 5)
    assert tw.sensor_state[sensor]["status"] != "ok"
    assert tw.isolated.sum() == 1
    assert tw.alert is None
    assert tw.confidence() < 1
    p.fix_sensor(sensor)
    go(p, tw, 4)
    assert tw.sensor_state[sensor]["status"] == "ok"


def test_survives_missing_context_and_garbage():
    p, tw = twin_for(7005)
    for k, rd in enumerate(run(p, 3)):
        if k % 5 == 0:
            rd.context[k % 6] = np.nan
        if k % 7 == 0:
            rd.sensors[:] = np.nan
        if k % 11 == 0:
            rd.sensors[k % 12] = 1e9
        tw.step(rd)
        assert np.isfinite(tw.x).all() and np.isfinite(tw.virtual).all()
    assert tw.alert is None


def test_same_seed_same_result():
    out = []
    for _ in range(2):
        p, tw = twin_for(7006)
        p.degrade("oil", 30)
        go(p, tw, 6)
        out.append((tw.x.copy(), tw.forecast()["rul"]))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1]


def test_whatif_leaves_live_twin_untouched_and_is_ordered(degraded):
    _, tw, _ = degraded
    before = tw.x.copy(), tw.P.copy(), tw.profile.copy(), tw.nominal.top
    r = {n: simulate(tw, Scenario(horizon_days=20, **k)) for n, k in dict(
        now={}, more=dict(load_mult=1.3), hot=dict(ambient_offset=8), less=dict(load_mult=.7),
        hurt=dict(extra_damage={"winding": .2}), fix=dict(maintain="winding", maintain_day=2),
        late=dict(maintain="winding", maintain_day=18)).items()}
    assert all(np.array_equal(a, b) for a, b in zip(before, (tw.x, tw.P, tw.profile, tw.nominal.top)))
    risk = {k: v["p_fail"] for k, v in r.items()}
    rul = {k: v["rul"][1] for k, v in r.items()}
    assert rul["more"] < rul["now"] < rul["less"]
    assert rul["hurt"] < rul["now"] and rul["hot"] < rul["now"] < rul["fix"]
    assert risk["fix"] <= risk["late"] <= risk["now"] <= risk["more"]
    assert max(v["ms"] for v in r.values()) < 3000


def test_whatif_rejects_bad_input(degraded):
    for bad in (dict(load_mult=9), dict(maintain="engine"), dict(horizon_days=0), dict(extra_damage={"x": .1})):
        with pytest.raises(ValueError):
            simulate(degraded[1], Scenario(**bad))


def test_recommendations(degraded):
    p, tw = twin_for(7007)
    go(p, tw, 2)
    assert planner.recommend(tw)["action"] == "continue"
    assert planner.recommend(tw, days_since_service=500)["action"] == "inspect"
    rec = planner.recommend(degraded[1])
    assert rec["action"] == "maintain" and rec["component"] == "winding" and rec["reasons"]
    assert rec["expected"]["p_fail"] <= rec["do_nothing"]["p_fail"]
    assert len(rec["options"]) >= 3


def test_pipeline_cannot_reach_ground_truth():
    """NFR-06: the prediction code neither imports the simulator nor touches truth."""
    for mod in (pipeline, planner, whatif):
        tree = ast.parse(inspect.getsource(mod))
        names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not {"plant", "Plant"} & (names | mods) and "truth" not in attrs
    # And in practice: a Reading carries only time, context and sensors.
    assert set(vars(Plant(1).step())) == {"t_h", "context", "sensors"}


def test_tree_scorers_match_the_training_libraries():
    import xgboost as xgb
    f = fit_forest(MODEL.healthy_z)
    x = np.random.default_rng(0).normal(0, 4, (300, len(SENSOR_NAMES)))
    fast = IsolationScorer(IsolationScorer.export(f))
    assert np.allclose([fast.score(v) for v in x], -f.score_samples(x))
    assert np.allclose([MODEL.forest.score(v) for v in x], -f.score_samples(x))     # the shipped arrays
    b = xgb.Booster()
    b.load_model(MODEL_DIR / "diagnosis.json")
    y = np.c_[x * 3, np.random.default_rng(1).uniform(0, 1.5, (300, 4))].astype(np.float32)
    y[::3, 2] = y[::5, 7] = np.nan
    d = DiagnosisScorer((MODEL_DIR / "diagnosis.json").read_text())
    assert np.allclose([d.predict(v) for v in y], b.inplace_predict(y), atol=1e-5)
