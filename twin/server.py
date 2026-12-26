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
    kind: Literal["degrade", "sudden", "sensor", "conditions"]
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


def create_app(db=None):
    engine = Engine(db or os.environ.get("TWIN_DB", str(ROOT / "data" / "twin.db")))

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

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(loop())
        yield
        task.cancel()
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
        if c.action == "start":
            engine.running = not engine.finished
        elif c.action == "pause":
            engine.running = False
        elif c.action == "step":
            for _ in range(4):
                engine.tick()
        elif c.action == "speed":
            engine.speed = c.speed or engine.speed
        elif c.action == "reset":
            engine.reset(c.scenario, c.seed)
        else:
            engine.load_replay(c.file)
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
                snap = await asyncio.to_thread(engine.snapshot)
                if snap["version"] != version:
                    version, last_day = snap["version"], -1.0
                    snap["reset"] = True
                rows = [r for r in list(engine.history) if r["d"] > last_day]
                if rows:
                    last_day = rows[-1]["d"]
                snap["history"] = rows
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
