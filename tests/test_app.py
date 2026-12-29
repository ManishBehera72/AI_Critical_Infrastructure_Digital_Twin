"""Engine, storage, replay and HTTP interface."""
import json

import pytest
from fastapi.testclient import TestClient

from twin.engine import Engine, EngineError
from twin.server import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(":memory:")) as c:
        yield c


@pytest.fixture(scope="module")
def engine():
    e = Engine()
    e.reset("normal", 3)
    e.inject("degrade", component="core", days=25)
    while e.recommendation["action"] != "maintain":
        assert e.tick() and e.day < 20
    return e


def test_engineer_decision_is_logged_and_carried_out(engine):
    rec = engine.recommendation
    with pytest.raises(EngineError):
        engine.decide(rec["id"] + 1, "approve", "A")
    with pytest.raises(EngineError):
        engine.decide(rec["id"], "approve", " ")
    engine.decide(rec["id"], "modify", "Engineer A", "crew free earlier", day=1, load=.8)
    assert engine.source.load_mult == pytest.approx(.8)
    with pytest.raises(EngineError):
        engine.decide(rec["id"], "approve", "Engineer A")
    for _ in range(96 * 3):
        engine.tick()
    assert engine.source.d[4] < .05 and engine.twin.alert is None
    assert engine.source.load_mult == pytest.approx(1)
    log = engine.records()
    assert log["decisions"][0]["decision"] == "modify" and json.loads(log["decisions"][0]["final"])["day"] == 1
    assert log["maintenance"][0]["kind"] == "repair"
    engine.flush()
    n = engine.store.db.execute("select count(*) from telemetry where run=?", (engine.store.run,)).fetchone()[0]
    assert n == engine.ticks


def test_rejected_advice_does_not_change_the_asset():
    e = Engine()
    e.reset("normal", 3)
    e.inject("degrade", component="core", days=25)
    while e.recommendation["action"] != "maintain":
        e.tick()
    e.decide(e.recommendation["id"], "reject", "Engineer B", "inspected, false alarm")
    assert not e.work_orders and e.source.load_mult == 1
    assert e.recommendation["status"] == "rejected"


def test_replay_warns_before_the_recorded_failure():
    e = Engine()
    e.load_replay("winding_failure.csv")
    while e.tick():
        pass
    assert "Winding failed" in e.finished and "days earlier" in e.finished
    assert (e.twin.t_h - e.first_alert) / 24 > 7
    with pytest.raises(EngineError):
        e.inject("degrade", component="core", days=25)


def test_replay_rejects_bad_files():
    e = Engine()
    for text in ("", "a,b\n1,2\n"):
        with pytest.raises(EngineError):
            e.load_replay("x.csv", text)
    with pytest.raises(EngineError):
        e.load_replay("../twin/engine.py")


def test_http(client):
    assert client.get("/api/meta").json()["components"][0]["id"] == "cooling"
    s = client.post("/api/control", json=dict(action="reset", scenario="high_load", seed=5)).json()
    assert s["scenario"] == "high_load" and not s["running"]
    assert client.post("/api/control", json=dict(action="step")).json()["day"] > s["day"]
    r = client.post("/api/whatif", json=dict(check_truth=True, scenarios=[
        dict(name="a"), dict(name="b", load_mult=1.3), dict(name="c", extra_damage=dict(core=.5))])).json()
    assert len(r) == 3 and all("truth" in x for x in r)
    assert client.post("/api/whatif", json=dict(scenarios=[dict(load_mult=50)])).status_code == 422
    assert client.post("/api/whatif", json=dict(scenarios=[dict(nonsense=1)])).status_code == 422
    assert client.post("/api/inject", json=dict(kind="degrade", args=dict(component="x"))).status_code == 422
    assert client.post("/api/inject", json=dict(kind="sensor", args=dict(sensor="h2", mode="stuck"))).json() == {"ok": True}
    assert client.post("/api/replay?name=x.csv", content=b"\xff\xfe").status_code == 422


def test_websocket_streams_state(client):
    with client.websocket_connect("/ws") as ws:
        m = ws.receive_json()
        assert m["reset"] and m["history"] and len(m["sensors"]) == 12
    with pytest.raises(Exception):
        with client.websocket_connect("/ws", headers=dict(origin="http://evil.example")) as ws:
            ws.receive_json()
