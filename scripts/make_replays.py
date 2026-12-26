"""Record two demo runs to data/*.csv (backup for a live demo)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from twin.plant import Plant
from twin.replay import write_csv


def record(name, seed, days, script):
    p, rows = Plant(seed), []
    for t in range(int((21 + days) * 96)):
        for at, action in script:
            if t == int((21 + at) * 96):
                action(p)
        rows.append((p.step(), p.truth()))
        if p.failed:
            break
    write_csv(ROOT / "data" / name, rows)
    print(name, len(rows), "rows; failed:", p.failed)


record("winding_failure.csv", 30001, 45, [(4, lambda p: p.degrade("winding", 32))])
record("cooling_fault_with_bad_sensor.csv", 30002, 35, [
    (4, lambda p: p.fault_sensor("vibration", "drift", 15)), (8, lambda p: p.degrade("cooling", 26))])
