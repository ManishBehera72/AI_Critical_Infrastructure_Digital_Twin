# Demo script (about 8 minutes)

Start the server and open http://127.0.0.1:8000. In the header choose a scenario, select **Load**, set the speed, then **Start**.
The same seed always gives the same run, so rehearse with seed 42.

| Step | Do | Point out |
|---|---|---|
| 1. Normal, high load | *Normal operation, high load*, 1 day/s | From day 3 the winding is hotter, but measured follows expected and no alarm is raised |
| 2. Cooling fault at low load | *Cooling fault at low load*, 12 hours/s | From day 4 temperatures are unremarkable, yet the cooling system is highlighted |
| 3. Slow degradation | *Slow degradation: winding hot spot*, 1 day/s | Health falls, risk rises, RUL shrinks. Tick **Compare with ground truth** |
| 4. What-if | Pause around day 25. **What-if** tab, tick the true outcome box, **Compare four plans** | More load is worse, an early repair is safer than a late one, and the dotted lines show what really happens |
| 5. Decision | **Live** tab, read the reasons, enter a name, **Approve**, then **Start** | The repair is carried out on the planned day and health recovers. See the **Records** tab |
| 6. Sensor faults | *Stuck and missing sensors*, 12 hours/s | Reported as sensor faults, not asset failure; confidence drops |
| 7. Judge's choice | *Normal operation*, then **Fault injection** at the bottom | Any component, severity, sensor, load or weather |
| 8. Evidence | **Performance** tab | Results on unseen units, and what they do not prove |

**Backup:** choose a recording under *Recordings*. `winding_failure.csv` plays a failure from start to end and reports how
many days earlier the twin warned.

**Replay your own data:** **Replay CSV** accepts 15-minute rows with the columns `t_h`, the 6 context values and the 12
signals (see the first line of any file in `data/`). Leave a cell empty when data is missing. The first 21 days
must be healthy operation.
