"""SQLite storage for telemetry, events, maintenance history and engineer decisions."""
import json
import sqlite3
import time
from pathlib import Path

from .asset import CONTEXT, INITIAL_HISTORY, SENSOR_NAMES

COLS = CONTEXT + SENSOR_NAMES


class Store:
    def __init__(self, path):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(f"""
            create table if not exists runs(id integer primary key, created real, source text, seed integer);
            create table if not exists telemetry(run integer, t_h real, {', '.join(c + ' real' for c in COLS)});
            create index if not exists telemetry_run on telemetry(run, t_h);
            create table if not exists events(run integer, t_h real, level text, component text, text text, factors text);
            create table if not exists maintenance(run integer, t_h real, component text, kind text, note text);
            create table if not exists decisions(id integer primary key, run integer, t_h real, recommendation text,
                decision text, engineer text, note text, final text);
        """)
        self.run = None

    def new_run(self, source, seed, start_h):
        self.run = self.db.execute("insert into runs(created, source, seed) values(?,?,?)",
                                   (time.time(), source, seed)).lastrowid
        for day, comp, kind, note in INITIAL_HISTORY:
            self.maintenance(start_h + day * 24, comp, kind, note)
        self.db.commit()

    def telemetry(self, rows):
        marks = ",".join("?" * (len(COLS) + 2))
        self.db.executemany(f"insert into telemetry values({marks})", [(self.run, *r) for r in rows])

    def event(self, e):
        self.db.execute("insert into events values(?,?,?,?,?,?)", (
            self.run, e["t_h"], e["level"], e["component"], e["text"], json.dumps(e["factors"])))

    def maintenance(self, t_h, component, kind, note):
        self.db.execute("insert into maintenance values(?,?,?,?,?)", (self.run, t_h, component, kind, note))

    def decision(self, t_h, rec, decision, engineer, note, final):
        return self.db.execute(
            "insert into decisions(run,t_h,recommendation,decision,engineer,note,final) values(?,?,?,?,?,?,?)",
            (self.run, t_h, json.dumps(rec), decision, engineer, note, json.dumps(final))).lastrowid

    def commit(self):
        self.db.commit()

    def rows(self, table, limit=200):
        assert table in ("events", "maintenance", "decisions")
        return [dict(r) for r in self.db.execute(
            f"select * from {table} where run=? order by t_h desc, rowid desc limit ?", (self.run, limit))]
