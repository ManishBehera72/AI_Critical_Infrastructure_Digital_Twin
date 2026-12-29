"""FastAPI backend:  python -m twin.server   then open http://127.0.0.1:8000"""
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agents.service import AgentService
from .engine import ROOT, Engine, EngineError

DIST = ROOT / "web" / "dist"
MAX_UPLOAD = 20_000_000


class Control(BaseModel):
    action: Literal["start", "pause", "step", "speed", "reset", "replay"]
    speed: int | None = Field(None, ge=1, le=384)
    scenario: str = "normal"
    seed: int = Field(42, ge=0, le=10**6)
    file: str | None = None


class Inject(BaseModel):
    kind: Literal["degrade", "sudden", "sensor", "conditions", "imbalance"]
    args: dict = {}


class WhatIf(BaseModel):
    scenarios: list[dict] = Field(min_length=1, max_length=5)
    check_truth: bool = False


class Decision(BaseModel):
    id: int
    decision: Literal["approve", "reject", "modify"]
    engineer: str = Field(min_length=1, max_length=80)
    note: str = Field("", max_length=500)
    action: str | None = None
    day: float | None = None
    load: float | None = None


class AgentRun(BaseModel):
    what_if: list[dict] | None = Field(None, max_length=8)
    use_llm: bool = False


def create_app(db=None):
    engine = Engine(db or os.environ.get("TWIN_DB", str(ROOT / "data" / "twin.db")))
    agent_service = AgentService(engine)

    def advance(n):
        for _ in range(n):
            if not engine.running or not engine.tick():
                break

    async def loop():
        """Advance the asset at the chosen speed without blocking the event loop."""
        owed, last = 0.0, time.perf_counter()
        while True:
            await asyncio.sleep(.05)
            now = time.perf_counter()
            if engine.running:
                owed = min(owed + (now - last) * engine.speed, engine.speed * .5 + 1)
                n = int(owed)
                owed -= n
                if n:
                    await asyncio.to_thread(advance, n)
            last = now

    async def agents_loop():
        """Let the agents report live while the simulation is running."""
        while True:
            await asyncio.sleep(.4)
            try:
                await asyncio.to_thread(agent_service.maybe_auto_run)
            except Exception:                                     # noqa: BLE001 - keep the twin loop alive
                pass

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(loop())
        agent_task = asyncio.create_task(agents_loop())
        yield
        task.cancel()
        agent_task.cancel()
        engine.flush()

    app = FastAPI(title="Transformer Digital Twin", lifespan=lifespan)
    app.state.engine = engine

    @app.exception_handler(EngineError)
    async def bad(_, e):
        return JSONResponse({"detail": str(e)}, 422)

    @app.get("/api/meta")
    def meta():
        return engine.meta()

    @app.get("/api/state")
    def state():
        return engine.snapshot()

    @app.post("/api/control")
    def control(c: Control):
        engine.control(**c.model_dump())
        return engine.snapshot()

    @app.post("/api/replay")
    async def upload(request: Request, name: str = "upload.csv"):
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_UPLOAD:
                raise HTTPException(413, "file is larger than 20 MB")
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(422, "file is not UTF-8 text") from None
        await asyncio.to_thread(engine.load_replay, name, text)
        return engine.snapshot()

    @app.post("/api/inject")
    def inject(i: Inject):
        try:
            engine.inject(i.kind, **i.args)
        except (TypeError, KeyError) as e:
            raise HTTPException(422, f"bad arguments: {e}") from None
        return {"ok": True}

    @app.post("/api/whatif")
    def whatif(w: WhatIf):
        return engine.whatif(w.scenarios, w.check_truth)

    @app.post("/api/decision")
    def decision(d: Decision):
        engine.decide(d.id, d.decision, d.engineer, d.note, d.action, d.day, d.load)
        return engine.snapshot()

    @app.get("/api/records")
    def records():
        return engine.records()

    @app.get("/api/results")
    def results():
        path = ROOT / "docs" / "results.json"
        if not path.is_file():
            raise HTTPException(404, "run scripts/evaluate.py first")
        return json.loads(path.read_text())

    # ---- multi-agent layer (additive; existing routes above are unchanged) ----
    @app.post("/api/agents/run")
    def agents_run(run: AgentRun | None = None):
        try:
            return agent_service.run(what_if=run.what_if if run else None,
                                     use_llm=bool(run and run.use_llm))
        except Exception as e:                                    # noqa: BLE001 - report as HTTP error
            raise HTTPException(500, f"agent run failed: {e}") from None

    @app.get("/api/agents/status")
    def agents_status():
        return agent_service.latest() or dict(workflow_status="idle", agent_status={}, execution_log=[])

    @app.get("/api/agents/history")
    def agents_history():
        return {"runs": agent_service.history()}

    @app.get("/api/agents/trend")
    def agents_trend():
        return {"points": agent_service.trend()}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        # Browsers do not apply same-origin rules to WebSockets, so check here.
        origin = sock.headers.get("origin")
        if origin and origin.split("://")[-1] != sock.headers.get("host"):
            await sock.close(1008)
            return
        await sock.accept()
        version, last_day = None, -1.0
        try:
            while True:
                snap, version, last_day = await asyncio.to_thread(engine.update_since, version, last_day)
                await sock.send_text(json.dumps(snap, allow_nan=False))
                await asyncio.sleep(.25)
        except (WebSocketDisconnect, RuntimeError):
            pass

    if DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(DIST / "index.html")
    return app


def main():
    import uvicorn
    uvicorn.run(create_app(), host=os.environ.get("TWIN_HOST", "127.0.0.1"), port=int(os.environ.get("TWIN_PORT", 8000)),
                log_level="warning")


if __name__ == "__main__":
    print("Transformer Digital Twin: http://127.0.0.1:" + os.environ.get("TWIN_PORT", "8000"))
    main()
