"""The bridge used by the static (Vercel) build."""
import json
import subprocess
import sys

from twin import browser


def ask(path, **body):
    return json.loads(browser.call(path, json.dumps(body) if body else ""))


def test_bridge_mirrors_the_api():
    browser.start()
    assert ask("meta")["ok"]["components"]
    first = json.loads(browser.snapshot())
    assert first["reset"] and first["history"]
    assert browser.advance(10) == 0                         # paused
    assert ask("control", action="start") == {"ok": {}}
    assert browser.advance(40, budget_s=30) == 40
    second = json.loads(browser.snapshot())
    assert "reset" not in second and second["history"][0]["d"] > first["history"][-1]["d"]
    assert len(ask("whatif", scenarios=[{}, dict(load_mult=1.2)])["ok"]) == 2
    assert ask("results")["ok"]["detection"]
    for bad in (ask("nope"), ask("inject", kind="degrade", args=dict(component="x")), ask("control", action="fly"),
                ask("replay", name="x.csv", text="a,b"), ask("inject")):
        assert "error" in bad


def test_runtime_needs_only_numpy():
    code = "import sys, twin.browser as b; b.start(); print([m for m in ('sklearn','scipy','xgboost','fastapi') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"
