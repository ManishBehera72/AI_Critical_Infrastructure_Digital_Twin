# Technical explanation

## Architecture

```
Simulator or CSV replay
  → context check → expected healthy values → residuals → sensor checks
  → damage and growth-rate filter (the twin state)
  → anomaly score → diagnosis → failure probability and RUL
  → what-if simulation → maintenance decision → engineer → dashboard
```

One reading arrives every 15 minutes of asset time with 6 context values (load, voltage, ambient, humidity,
rain, wind) and 12 signals. Five signals go beyond the original signal list: bottom-oil temperature, moisture,
carbon monoxide, vibration harmonic ratio and acoustic level. They were added so that each component has at
least three related signals. With fewer, a drifting sensor cannot be told from a real fault.

## How each question is answered

**What is normal now?** A thermal model with datasheet-style constants predicts oil and winding temperature from
load and weather. Ridge regression on 18 physics features turns that into an expected value for every signal. The
first 21 days of each unit (assumed healthy) then correct for that unit's own calibration. The residual is measured
minus expected, so a high temperature under high load is not an anomaly.

**How healthy is each component?** A Kalman filter tracks damage (0 = new, 1 = failed) and growth rate for
cooling, oil, winding, insulation and core. It compares residuals with fault fingerprints learned from separate
training units. Insulation stress uses the IEC 60076-7 ageing law, V = 2^((T − 98)/6).

**Is it abnormal?** The anomaly score is the larger of a normalised residual distance and an Isolation Forest score.
An alert needs persistence (6 to 12 h) and must still hold after removing any single sensor.

**Is it the sensor?** Missing, frozen and noisy signals are found directly. Drift and bias are found by asking
whether leaving out one sensor makes all the others agree again. A bad sensor is excluded, the twin uses its own
estimate instead, and confidence drops. The sensor returns to service after 24 clean hours.

**Which component?** An XGBoost classifier and the filter each give a probability; their combination is the diagnosis.
A dependency graph (cooling → oil → winding → insulation, core → winding) shows likely causes and what is at risk next.

**When will it fail?** 400 to 600 plausible states are drawn from the filter and run to full damage, including the
feedback that damage raises temperature and so stress. This gives the RUL median, an 80% range and failure
probabilities. The growth rate cannot fall below 85% of its average since onset, because damage does not heal.

**What if?** The same sampled states run forward hour by hour with changed load, weather, component health or repair
date. This happens on a copy; the live twin does not change.

**What should we do?** The planner compares 3 load levels with up to 11 repair choices by expected cost, subject to a 5%
limit on failure probability in 45 days and to crew lead times. **The costs in `twin/asset.py` are illustrative
and must be replaced with the owner's figures.** An engineer must approve a plan before anything changes.

## Keeping the evaluation honest

- The twin receives only time, context and signals. A test checks that the prediction code neither imports the
  simulator nor reads true values. True damage is a label only in training, on separate units.
- Every simulated unit has its own thermal constants, fault gains, ageing exponents and sensor offsets, all unknown to the twin.
- Seeds: training 1000-2099, tuning 9000-9599, reported results 20000-20599. The final set was not used for tuning.

## Results

Main results are in the [README](../README.md). Further findings:

| Finding | Result |
|---|---|
| Fixed-limit alarms on the same episodes | F1 0.41, against 0.96 for the twin |
| Sensor faults detected / right sensor named | 100% / 98% of 40 |
| Sensor faults that also raised an asset alert | 8%; 70% with the sensor checks off (first 20 episodes) |
| Component health error | 3.1 points |
| Winding hot-spot error | 1.7 °C RMS |
| 80% RUL range contains the truth | 90%, so the range is slightly too wide |
| 14-day failure probability | Brier 0.060, against 0.225 with no skill |
| What-if: health after 14 days | 4.3 points mean error; the 80% range always held the truth, so it is too wide |
| Mean cost per unit in 120 days (illustrative) | twin ₹12.5 lakh, fixed limits ₹19.8, calendar ₹26.7, run to failure ₹91.6 |

**What the ML models add.** On 30 comparison runs, detection and localisation were the same with and without the
Isolation Forest and XGBoost. On this data the physics-informed filter does the work, and the two models are an
independent second opinion. They may matter more for faults outside the five fingerprints; this was not tested.

**Comparison limits.** Fixed limits were set from each unit's commissioning data, and a tuned installation could do
better. The calendar policy inspects every 45 days and repairs damage above 25%.

## Limitations

- Everything is simulated. Thermal, gas and vibration behaviour is simplified, and the simulator and the twin share
  the same type of equations. Real accuracy is unknown until tested on field data.
- The first 21 days must be healthy. Damage already present then becomes part of "normal".
- A cooling fault below about 5% damage looks like normal variation between units. Most false alarms were of this kind.
- A biased (not missing) load or ambient sensor is not detected and would look like an asset fault.
- Slow sensor drift can raise a brief asset alert before the sensor is identified (3 of 40 cases).
- Diagnosis covers five fault types. Lightning, short circuits and other sudden events are not modelled.
- This is decision support for a demonstration, not a protection system. A qualified engineer must review any real use.

## Requirement coverage

| Requirement | Where | Test |
|---|---|---|
| FR-01, 02 simulate, replay, ingest | `plant.py`, `replay.py`, `engine.py` | `test_replay_*`, `test_http` |
| FR-03, 04, 05 state, residuals, persistent alerts | `pipeline.py` | `test_high_load_raises_temperature_but_no_alarm` |
| FR-06 live view and highlight | `web/src` | checked by hand in a browser |
| FR-07 progressive faults | `Plant.degrade` | `test_degradation_is_tracked_and_rul_falls` |
| FR-08 diagnosis with signals | `Twin._diagnose`, `contributions` | `test_cooling_fault_at_low_load_is_found` |
| FR-09, 10 risk, trend, RUL range | `Twin.forecast` | `test_degradation_is_tracked_and_rul_falls` |
| FR-11 sensor faults | `Twin._check_sensors` | `test_sensor_fault_is_not_reported_as_asset_fault` |
| FR-12, 13, 14 what-if on a copy, comparison | `whatif.py` | `test_whatif_leaves_live_twin_untouched_and_is_ordered` |
| FR-15 recommendation with reasons | `planner.py` | `test_recommendations` |
| FR-16 approve, reject, modify, log | `Engine.decide`, `store.py` | `test_engineer_decision_is_logged_and_carried_out` |
| FR-17 performance and truth | `scripts/evaluate.py`, Performance tab | `docs/results.json` |
| NFR-03 bad data | `Twin._clean_context` | `test_survives_missing_context_and_garbage` |
| NFR-04 reproducibility | seeded generators | `test_same_seed_same_result` |
| NFR-06 no truth in the pipeline | `Reading` interface | `test_pipeline_cannot_reach_ground_truth` |
