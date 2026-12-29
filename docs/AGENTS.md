# Multi-agent layer (Section 8 — Multi-Agent Infrastructure)

Four specialist agents wrap the existing digital twin. They share one structured state and are
coordinated by a LangGraph state graph. A new dashboard tab **Multi-Agent** shows the live agent
workflow. Phase imbalance is now modelled as a three-phase load-sharing condition.

## Compatibility report

The workspace holds only this repository (`AI_Critical_Infrastructure_Digital_Twin`). There is no
separate three-phase "GridTwin AI" project here. The class names in the task brief
(`ThreePhaseTransformerModel`, `TransformerThermalModel`, `TransformerAgeingModel`,
`ThreePhaseDigitalTwin`, `FaultInjector`, `TransformerOperatingProfile`) do not exist in this code.
Their functions exist under other names:

| Task brief concept | Existing code reused by the agents |
|---|---|
| Transformer simulation | `Plant` in `twin/plant.py` (5 MVA 33/11 kV oil-cooled unit, now with optional three-phase load sharing) |
| Thermal / ageing model | `twin/physics.py` (`NominalModel`, `ageing_factor`, `stress`) and `Twin` in `twin/pipeline.py` |
| Digital twin state | `Twin` (`damage`, `health`, `level`, `probs`, `sensor_state`, `alert`, `forecast`) |
| Fault injection | `Engine.inject` and `Plant.degrade`, `Plant.damage`, `Plant.fault_sensor`, `Plant.set_phase_imbalance` |
| Operating profile | `Plant._environment` daily load/weather curve; `Twin.profile` |
| Scenarios | `Engine.SCENARIOS` (cooling fault, winding/insulation/core/oil degradation, stuck/missing/drifting sensors, high load, moderate/severe phase imbalance) |
| Anomaly / diagnosis | `Twin.score`, `Twin.probs`, `Twin.alert`, `Twin.evidence`, `Twin.causal_paths`, isolation forest and XGBoost classifier |
| Sensor fault detection | `Twin._check_sensors`, `Twin.sensor_state` (`missing`, `stuck`, `noisy`, `drifting`) |
| Prediction / RUL | `Twin.forecast` (failure probability, RUL median and 80% range) |
| What-if simulation | `whatif.simulate` and `whatif.Scenario` on a sampled copy of the twin belief |
| Maintenance logic | `planner.recommend` (cost, risk limit, crew lead time, engineer approval via `Engine.decide`) |

**Faults that cannot be claimed:** other three-phase electrical faults such as single-phasing or a
broken conductor are not modelled. Phase imbalance is supported for the five modelled fault types,
overload, high ambient temperature and the five sensor fault modes.

## New files

| File | Role |
|---|---|
| `twin/agents/state.py` | Typed shared state, Pydantic output contracts, telemetry/twin summaries, JSON conversion |
| `twin/agents/diagnosis.py` | `TransformerDiagnosisAgent` |
| `twin/agents/prediction.py` | `TransformerPredictionAgent` |
| `twin/agents/simulation.py` | `TransformerSimulationAgent` |
| `twin/agents/maintenance.py` | `TransformerMaintenanceAgent` |
| `twin/agents/orchestrator.py` | `TransformerAgentOrchestrator` (LangGraph `StateGraph`) |
| `twin/agents/llm.py` | Optional local Ollama narrator; deterministic fallback |
| `twin/agents/service.py` | Runs the orchestrator on the live `Engine` state |
| `scripts/demo_agents.py` | Runs four demo scenarios and saves full traces in `docs/agent_traces/` |
| `tests/test_agents.py` | Agent, routing, phase, safety and API tests |
| `web/src/Agents.jsx` | New **Multi-Agent** dashboard tab (existing panels untouched) |

Modified files: `twin/asset.py` (phase constants), `twin/plant.py` (three-phase load sharing, balanced
by default), `twin/whatif.py` (optional `phase_factors` field), `twin/engine.py` (two imbalance
scenarios, `inject("imbalance")`, `phase_state()`), `twin/server.py` (additive agent routes and
`imbalance` injection kind), `requirements.txt` (`langgraph>=0.2`), `web/src/main.jsx` (new nav tab),
`web/src/style.css` (a few classes for the new tab), `web/dist/` (rebuilt dashboard).

## Phase imbalance model

- `asset.py`: three-phase secondary rated current 262.4 A (5 MVA, 11 kV). Presets:
  moderate `(1.12, 0.95, 0.93)` and severe `(1.40, 0.80, 0.80)` relative to the mean phase current.
- `Plant.set_phase_imbalance(phase, severity)` rotates the presets so the chosen phase is the hottest.
  `Plant.phase_reading()` returns per-phase currents, voltages, current unbalance percent,
  negative-sequence ratio, affected phase and severity. It uses no random numbers.
- Balanced default leaves every existing calculation identical (verified by re-running the full
  evaluation: all accuracy, RUL, detection, what-if, sensor and policy numbers are bit-identical;
  only timing fields changed with machine load).
- Physics effect: the most loaded phase current drives the winding hot spot; RMS phase heating drives
  oil and losses. The twin still sees only its 12 signals and 6 context values. The agents read the
  phase measurements. The twin does not see the phase data.
- What-if: `Scenario.phase_factors` adds three load-sharing factors. `None` means balanced. The
  Simulation Agent compares rebalancing against load reduction and repair timing.
- Diagnosis thresholds: unbalance 2–5% low, 5–15% moderate, 15–30% high, 30%+ critical.
- Scenarios: `phase_imbalance_moderate` and `phase_imbalance_severe` inject phase B imbalance on day 2.
  Testers can also call `POST /api/inject` with `{"kind": "imbalance", "args": {"phase": "B", "severity": "severe"}}`.

## Workflow and conditional routing

```
START -> diagnosis
diagnosis -- normal (category none) or failed --> finalize
diagnosis -- physical / sensor / operational / phase_imbalance --> prediction
prediction -- completed --> simulation
prediction -- failed    --> maintenance        (simulation skipped, no zero-risk guess)
simulation -- completed or failed --> maintenance
maintenance --> finalize -> END
```

- Normal operation runs only the Diagnosis Agent and returns "Continue monitoring".
- A failed agent is recorded in `errors` and `agent_status`; its result is kept as failed. Simulation
  failure gives `comparison: {}` and empty alternatives, never invented numbers. The workflow status
  becomes `completed_partial` when another agent still produced a result.
- The Maintenance Agent always returns `review_status: "pending"` and `executed: false`. It never
  changes the asset or operating conditions. Approval still uses the existing `/api/decision` route.
- `whatif.simulate` and `planner.recommend` work on copies. Tests check the live twin (`x`, `P`,
  `profile`, context, nominal temperature, time) and its forecast are unchanged after a workflow.
- No agent imports the simulator or `engine`, and no agent reads truth values.

## State and execution log

`AgentState` contains: `run_id`, `asset_id`, `timestamp`, `telemetry`, `twin_state`,
`diagnosis_result`, `prediction_result`, `simulation_results`, `maintenance_result`, `agent_status`,
`execution_log`, `errors`, `workflow_status`, `final_decision`, `routing`, `orchestration_ms`,
`orchestration_overhead_ms`.

Every log entry has: agent name, task, input references, output, status, duration in ms and error.
Outputs pass through Pydantic validation before the next agent receives them.

## Dashboard: Multi-Agent tab

The existing tabs (`Live`, `What-if`, `Performance`, `Records`) and the 3D/2D transformer view are
unchanged. The new **Multi-Agent** tab shows actual backend execution events:

- Orchestrator status, run id, timestamp, orchestration time and overhead, current task.
- Status card for each of the four agents with its task and duration (real status, skipped agents
  shown as "not needed").
- Execution timeline with received input references and errors.
- Agent-to-agent routing messages and expandable run trace.
- Individual results for Diagnosis, Prediction, Simulation (alternatives table) and Maintenance.
- Final engineering recommendation with review status and the note that nothing executes
  automatically.
- In the browser-only (Vercel) build, the tab shows a note that multi-agent orchestration needs the
  local Python server. No fake status is shown.
- **Live mode:** while the simulation is running, the server runs the agents automatically. A new
  report starts when the live state changes in a meaningful way: a new or changed alert, a sensor
  status change, a phase-imbalance change, a component level change, and every 2 asset days. Runs
  are at least 2.5 s apart. Paused simulation gives no automatic runs. Each report records
  `run_mode` ("live" or "manual"), `trigger`, `asset_day` and `engine_version`.
- The tab polls `/api/agents/status` and `/api/agents/trend` every 1.5 s, so the latest report and
  live graphs update on screen as the simulation advances. Graphs: agent-reported 14-day and 30-day
  failure risk, RUL median with 80% range, anomaly score, and phase unbalance when present, plus a
  live report table (day, trigger, fault found, recommended action, report time).

## Optional local LLM

By default all agents are deterministic Python. To add a short written explanation through a local
Ollama model (no cloud):

```
ollama pull qwen3:4b
set GRIDTWIN_USE_LLM=1            (or send {"use_llm": true} to /api/agents/run)
```

Environment values: `GRIDTWIN_OLLAMA_URL` (default `http://127.0.0.1:11434`), `GRIDTWIN_OLLAMA_MODEL`
(default `qwen3:4b`). All four agents share one model. If Ollama is absent the run still completes and
adds a limitation line. The LLM only writes an `explanation` field; it does not calculate values.

## API (additive)

| Route | Purpose |
|---|---|
| `POST /api/agents/run` | Runs the workflow on the current twin. Body: `{"what_if": [scenario...], "use_llm": false}` (both optional). Returns the full state and trace. |
| `GET /api/agents/status` | Latest run, or `{"workflow_status": "idle", ...}`. |
| `GET /api/agents/history` | Last 20 runs (full states). |
| `GET /api/agents/trend` | Compact points for live graphs: asset day, trigger, risk, RUL, anomaly score, weakest health, phase unbalance, fault and recommended action. |

A `what_if` scenario uses the existing `whatif.Scenario` fields: `name`, `load_mult`,
`ambient_offset`, `heavy_rain`, `extra_damage`, `maintain`, `maintain_day`, `horizon_days`,
`phase_factors`.

## Demo traces and measured timing

`python scripts/demo_agents.py` writes four complete traces to `docs/agent_traces/`:

| Trace | Finding | Maintenance recommendation | Workflow ms | Agent time ms | Overhead ms |
|---|---|---|---|---|---|
| `scenario_a_cooling_degradation.json` | Cooling degradation | Inspect cooling equipment | 3046 | 3031 | 15 |
| `scenario_b_phase_imbalance.json` | Phase imbalance, phase B, 40% | Investigate phase imbalance | 1483 | 1476 | 6 |
| `scenario_c_sensor_failure.json` | Frozen sensor | Investigate sensor | 1184 | 1177 | 7 |
| `scenario_d_overload.json` | Overload | Reduce transformer loading | 1155 | 1149 | 6 |

All runs are marked `completed`, with all four agents completed and `review_status: pending`.
Most of the workflow time is the existing what-if Monte Carlo runs (about 1–2 s). The LangGraph
routing overhead is 6–15 ms. While the simulation runs, the server repeats the workflow automatically
and the **Multi-Agent** tab shows each live report and its graphs. The existing twin update time is
0.47 ms median per reading (`docs/results.json`). The agent layer does not change it. Running the
agents does not change the twin state or forecast. The full evaluation `scripts/evaluate.py` was rerun
after the phase changes: all accuracy, RUL, detection, what-if, sensor and policy results are identical
to before.

Run the tests with `python -m pytest tests/test_agents.py -q`. The existing test suite stays unchanged.
