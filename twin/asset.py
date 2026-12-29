"""Asset definition: components, sensors, dependency graph and cost assumptions.

Asset: a 5 MVA, 33/11 kV oil-cooled distribution transformer with fan cooling
(simulated). This is design knowledge an owner would really have; nothing here
comes from the simulator's hidden state.
"""
DT_H = 0.25                 # one tick = 15 minutes of asset time
TICKS_PER_DAY = int(24 / DT_H)

COMPONENTS = ["cooling", "oil", "winding", "insulation", "core"]
COMPONENT_NAMES = {
    "cooling": "Cooling system", "oil": "Oil", "winding": "Winding",
    "insulation": "Insulation", "core": "Core",
}
FAILURE_MODES = {
    "cooling": "Cooling failure (fouled radiator or lost fans)",
    "oil": "Oil leak with moisture ingress",
    "winding": "Winding hot spot",
    "insulation": "Accelerated insulation ageing",
    "core": "Loose core",
}

# Operating context explains *why* a reading is high. It is not health evidence.
CONTEXT = ["load", "voltage", "ambient", "humidity", "rain", "wind"]
CONTEXT_INFO = {
    "load": ("Load current", "pu"), "voltage": ("Voltage", "pu"),
    "ambient": ("Ambient temperature", "°C"), "humidity": ("Humidity", "%"),
    "rain": ("Rainfall index", "0-1"), "wind": ("Wind", "m/s"),
}
CONTEXT_RANGE = {
    "load": (0, 2.0), "voltage": (0.5, 1.4), "ambient": (-30, 65),
    "humidity": (0, 100), "rain": (0, 1), "wind": (0, 60),
}

# Three-phase secondary load sharing. Factors are relative to the mean phase current.
# The asset is a 5 MVA, 33/11 kV transformer: rated secondary line current = 5e6 / (sqrt(3) * 11 kV).
PHASES = ["A", "B", "C"]
RATED_CURRENT_A = 262.4
PHASE_IMBALANCE_PRESETS = {
    "moderate": (1.12, 0.95, 0.93),
    "severe": (1.40, 0.80, 0.80),
}

# name: (label, unit, component it mainly informs, physical min, physical max)
SENSORS = {
    "top_oil":      ("Top-oil temperature", "°C", "cooling", -30, 180),
    "bottom_oil":   ("Bottom-oil temperature", "°C", "cooling", -30, 160),
    "fan_current":  ("Fan status (bank current)", "A", "cooling", -2, 40),
    "oil_level":    ("Oil level", "%", "oil", 0, 110),
    "moisture":     ("Moisture in oil", "ppm", "oil", -5, 400),
    "winding_temp": ("Winding temperature", "°C", "winding", -30, 260),
    "h2":           ("Dissolved hydrogen", "ppm", "winding", -20, 5000),
    "c2h2":         ("Dissolved acetylene", "ppm", "winding", -5, 2000),
    "co":           ("Dissolved carbon monoxide", "ppm", "insulation", -50, 9000),
    "vibration":    ("Tank vibration", "mm/s", "core", -1, 50),
    "vib_harm":     ("Vibration harmonic ratio", "ratio", "core", -0.5, 5),
    "acoustic":     ("Acoustic level", "dB", "core", 20, 130),
}
SENSOR_NAMES = list(SENSORS)

# Directed causal graph. Every edge is a mechanism that the forecast also models.
EDGES = [
    ("cooling", "oil", "lost cooling raises the oil temperature"),
    ("oil", "winding", "hotter or less oil raises the winding temperature"),
    ("oil", "insulation", "moisture in the oil speeds up paper ageing"),
    ("winding", "insulation", "a hotter winding doubles paper ageing every 6 °C"),
    ("core", "winding", "a loose core shakes the winding"),
]

# ILLUSTRATIVE planning assumptions in ₹ lakh - replace with the owner's figures.
COSTS = {
    "cooling":    dict(failure=25, repair=1.5, outage_h=6,  lead_days=1),
    "oil":        dict(failure=35, repair=2.0, outage_h=12, lead_days=2),
    "winding":    dict(failure=90, repair=15,  outage_h=72, lead_days=5),
    "insulation": dict(failure=90, repair=18,  outage_h=72, lead_days=7),
    "core":       dict(failure=50, repair=6,   outage_h=36, lead_days=3),
}
OUTAGE_COST_PER_H = 0.10        # planned outage
UNPLANNED_OUTAGE_H = 168        # hours lost after an in-service failure
UNPLANNED_COST_PER_H = 0.20
CURTAIL_COST_PER_DAY = 1.0      # per day, per 1.0 pu of load shed
EXPEDITE_COST = 1.0             # repair arranged inside the normal planning window
PLANNING_WINDOW_DAYS = 3
INSPECTION_COST = 0.15
MAX_ACCEPTED_FAILURE_PROB = 0.05

# Example nameplate history, seeded into the database for a new asset.
OPERATING_AGE_YEARS = 14
SERVICE_INTERVAL_DAYS = 365
INITIAL_HISTORY = [
    (-1460, "oil", "repair", "Gasket replaced after minor oil seepage"),
    (-730, "core", "inspection", "Core clamping checked, within limits"),
    (-300, "cooling", "inspection", "Fans tested, radiator washed"),
    (-120, "oil", "inspection", "Oil sample normal"),
]
