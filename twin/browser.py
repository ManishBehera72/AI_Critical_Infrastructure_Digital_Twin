"""Runs the twin inside a web browser (Pyodide) for static hosting such as Vercel.

Same engine as the server. A JavaScript worker calls `call` for each request and `advance` in a
loop. Each visitor gets a private twin; nothing is sent to a server.
"""
import json
import time

from .engine import ROOT, Engine, EngineError

engine = None
_sent = dict(version=None, day=-1.0)


def start():
    global engine
    engine = Engine()


def call(path, body):
    """Mirror of the HTTP API. Returns JSON: {"ok": data} or {"error": text}."""
    b = json.loads(body) if body else {}
    try:
        if path == "meta":
            out = engine.meta()
        elif path == "control":
            engine.control(**b)
            out = {}
        elif path == "inject":
            engine.inject(b["kind"], **b.get("args", {}))
            out = {}
        elif path == "whatif":
            out = engine.whatif(b["scenarios"], b.get("check_truth", False))
        elif path == "decision":
            engine.decide(b.pop("id"), **b)
            out = {}
        elif path == "records":
            out = engine.records()
        elif path == "results":
            out = json.loads((ROOT / "docs" / "results.json").read_text())
        elif path == "replay":
            engine.load_replay(b["name"], b["text"])
            out = {}
        else:
            return json.dumps(dict(error="unknown request"))
        return json.dumps(dict(ok=out), allow_nan=False)
    except (EngineError, TypeError, KeyError) as e:
        return json.dumps(dict(error=str(e)))


def advance(ticks, budget_s=.15):
    """Process up to `ticks` readings, but hand control back before the page feels slow."""
    end = time.perf_counter() + budget_s
    for n in range(int(ticks)):
        if not engine.running or time.perf_counter() > end:
            return n
        engine.tick()
    return int(ticks)


def snapshot():
    snap, _sent["version"], _sent["day"] = engine.update_since(_sent["version"], _sent["day"])
    return json.dumps(snap, allow_nan=False)
