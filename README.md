# Transformer Digital Twin: AI failure prediction

A software digital twin of a 5 MVA oil-cooled distribution transformer, built for
CHAKRAVYUH 2.0, problem statement GITACVPS002. It learns what is normal for the present load and
weather, finds developing faults, tells broken sensors from a failing asset, estimates remaining
useful life (RUL) with a range, runs what-if scenarios and recommends an action that an engineer
approves, changes or rejects.

![Live view](docs/live.png)

## Run it

You need Python 3.11 or newer. The trained models and the built dashboard are in the repository, so
Node.js, a GPU and an internet connection are not needed after the install.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m twin.server
```

Open http://127.0.0.1:8000. On Windows use `.venv\Scripts\python` and `.venv\Scripts\pip`.
[docs/DEMO.md](docs/DEMO.md) is a step-by-step script for the judging demo.

## Deploy to Vercel

1. In Vercel choose **Add New → Project** and import this repository.
2. Set **Application Preset** to **Other**. Vercel may preselect *Services* because it finds both Python and Vite; do not
   use that or the FastAPI option. Keep the root directory at `./`. `vercel.json` holds the build settings.
3. Select **Deploy**. Each later push to `main` deploys again.

Vercel does not keep a Python server running, so this build runs the same Python twin inside the visitor's browser
with [Pyodide](https://pyodide.org). What that means:

- The first visit downloads about 16 MB from the jsDelivr CDN, so open the page once before a demo.
- Every visitor has a private twin. Records are kept in memory and a reload clears them.
- It is slower than the server version, at roughly 1.5 days of asset time per second at best.

For an offline demo or a SQLite file that is kept, use the server version above.

## Results on unseen units

120 monitoring episodes, 60 what-if checks and 80 policy runs, on random seeds never used for training or
tuning. Full numbers are in [docs/results.json](docs/results.json).

| Measure | Goal | Result |
|---|---|---|
| Anomaly detection F1 | at least 0.85 | **0.96** (precision 0.93, recall 1.00) |
| False alarms, share of normal time | below 5% | **0.7%** |
| Fault localisation | at least 80% | **98%** |
| Warned before failure | at least 90% | **100%** of 41 failures, median 34 days ahead |
| RUL error at half of the degradation period | within 20% | **13%** median; 76% of runs were within 20% |
| Update time per reading | under 1 s | **0.23 ms** median |
| What-if response | under 3 s | **60 ms** slowest |

**All data is synthetic. These results do not show accuracy on a real transformer.** The simulator and the
twin share the same type of physics, which makes the task easier than reality. See
[limitations](docs/TECHNICAL.md#limitations).

## Commands

These need `pip install -r requirements-dev.txt` (scikit-learn, XGBoost, pytest). Running the twin needs only NumPy and FastAPI.

| Task | Command |
|---|---|
| Tests (about 20 s) | `python -m pytest -q` |
| Retrain the models (about 30 s on 4 cores) | `python -m twin.train` |
| Repeat the evaluation (about 2 min on 4 cores) | `python scripts/evaluate.py` |
| Record the demo replays again | `python scripts/make_replays.py` |
| Rebuild the dashboard | `cd web && npm ci && npm run build` |
| Build the Vercel version | `cd web && npm ci && npm run build:browser` |

## Layout

| Path | Content |
|---|---|
| `twin/plant.py` | Simulated transformer: the only code that knows the true damage |
| `twin/physics.py`, `twin/pipeline.py` | The twin: baseline, sensor checks, state filter, diagnosis, RUL |
| `twin/whatif.py`, `twin/planner.py` | Scenario simulation and maintenance decision |
| `twin/engine.py`, `twin/store.py`, `twin/server.py` | Live run, SQLite storage, API and WebSocket |
| `twin/browser.py`, `web/src/twin.worker.js` | The same twin running in the browser (Vercel) |
| `twin/trees.py` | NumPy scoring of the trained Isolation Forest and XGBoost models |
| `twin/train.py`, `scripts/evaluate.py` | Training and held-out measurement |
| `web/` | React and Plotly dashboard |

The **Multi-Agent** tab runs four specialist agents (diagnosis, prediction, simulation, maintenance planning) through a LangGraph workflow and shows the live trace. Details: [docs/AGENTS.md](docs/AGENTS.md).

How it works, assumptions and requirement coverage: [docs/TECHNICAL.md](docs/TECHNICAL.md).
