"""Recorded telemetry as a data source: backup for a live demo, and 'would we have been warned?'"""
import csv
import io

import numpy as np

from .asset import COMPONENTS, CONTEXT, DT_H, SENSOR_NAMES
from .plant import Reading

HEADER = ["t_h"] + CONTEXT + SENSOR_NAMES
TRUTH = [f"truth_{c}" for c in COMPONENTS] + ["truth_hotspot"]
COMMISSION_TICKS = int(21 * 24 / DT_H)


def write_csv(path, rows):
    """rows: iterable of (Reading, truth dict)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER + TRUTH)
        for rd, tr in rows:
            w.writerow([f"{rd.t_h:g}"] + [f"{v:.4g}" if np.isfinite(v) else "" for v in (*rd.context, *rd.sensors)]
                       + [f"{v:.4g}" for v in (*tr["damage"], tr["hotspot"])])


class ReplaySource:
    """Plays a CSV back. Truth columns are optional and are only ever offered to the evaluation view."""

    def __init__(self, text, name="replay"):
        rows = list(csv.DictReader(io.StringIO(text)))
        missing = [c for c in HEADER if not rows or c not in rows[0]]
        if missing:
            raise ValueError("CSV is empty or lacks columns: " + ", ".join(missing[:6]))
        if len(rows) < COMMISSION_TICKS + 96:
            raise ValueError(f"CSV needs at least 22 days of 15-minute rows ({COMMISSION_TICKS + 96}); "
                             "the first 21 days teach the healthy baseline")
        num = lambda v: float(v) if v not in ("", None) else np.nan
        try:
            data = np.array([[num(r[c]) for c in HEADER] for r in rows])
            self.truth_rows = (np.array([[num(r[c]) for c in TRUTH] for r in rows]) if TRUTH[0] in rows[0] else None)
        except ValueError as e:
            raise ValueError(f"CSV has a non-numeric value: {e}") from None
        step = np.diff(data[:, 0])
        if not np.allclose(step, DT_H, atol=1e-3):
            raise ValueError("t_h must be in hours and advance by 0.25 (15 minutes) per row")
        n = 1 + len(CONTEXT)
        self.readings = [Reading(r[0], r[1:n], r[n:]) for r in data]
        self.name, self.i = name, COMMISSION_TICKS

    def commissioning(self):
        return self.readings[:COMMISSION_TICKS]

    def step(self):
        if self.i >= len(self.readings):
            return None
        self.i += 1
        return self.readings[self.i - 1]

    def truth(self):
        if self.truth_rows is None:
            return None
        r = self.truth_rows[self.i - 1]
        failed = COMPONENTS[int(np.nanargmax(r[:-1]))] if np.nanmax(r[:-1]) >= .9995 else None
        return dict(damage=r[:-1], hotspot=r[-1], top_oil=np.nan, failed=failed, fail_t=None)
