import { useEffect, useMemo, useState } from 'react'
import { api, IN_BROWSER, pct, days } from './api.js'
import { Chip } from './panels.jsx'
import { Chart, line, band, useTheme } from './Chart.jsx'

const AGENTS = [
  ['diagnosis', 'Diagnosis Agent'],
  ['prediction', 'Prediction Agent'],
  ['simulation', 'Simulation Agent'],
  ['maintenance', 'Maintenance Agent'],
]
const STATE_LEVEL = { completed: 'good', completed_normal: 'good', completed_partial: 'warning', failed: 'critical', running: 'warning' }
const statusChip = (s) => <Chip level={STATE_LEVEL[s] ?? (s === 'failed' ? 'critical' : 'good')}>{String(s ?? 'pending').replace('_', ' ')}</Chip>

export function Agents() {
  const dark = useTheme()
  const [state, setState] = useState(null), [trend, setTrend] = useState([]), [busy, setBusy] = useState(false), [err, setErr] = useState(null)

  useEffect(() => {
    if (IN_BROWSER) return
    let stop = false
    const pull = async () => {
      try {
        const [s, tr] = await Promise.all([api('agents/status'), api('agents/trend')])
        if (stop) return
        if (s && s.workflow_status !== 'idle') setState((prev) => (prev && prev.run_id === s.run_id ? prev : s))
        if (tr && Array.isArray(tr.points)) setTrend(tr.points)
      } catch (e) { /* keep the last known report; the next poll retries */ }
    }
    pull()
    const id = setInterval(pull, 1500)
    return () => { stop = true; clearInterval(id) }
  }, [])

  const points = useMemo(() => {
    if (!trend.length) return []
    const ver = Math.max(...trend.map((p) => p.engine_version ?? 0))
    return trend.filter((p) => (p.engine_version ?? 0) === ver && p.asset_day != null)
      .sort((a, b) => (a.asset_day - b.asset_day) || String(a.timestamp).localeCompare(String(b.timestamp)))
  }, [trend])

  const charts = useMemo(() => {
    if (points.length === 0) return null
    const x = points.map((p) => p.asset_day)
    const ris = (k) => points.map((p) => (p[k] == null ? null : 100 * p[k]))
    return {
      risk: [line(x, ris('risk_30d'), '30-day failure risk', 's1'), line(x, ris('risk_14d'), '14-day failure risk', 's2')],
      rul: [...band(x, points.map((p) => p.rul_p10 ?? 365), points.map((p) => p.rul_p90 ?? 365), 's1'),
        line(x, points.map((p) => p.rul_median ?? 365), 'RUL median', 's1')],
      score: [line(x, points.map((p) => p.anomaly_score), 'Anomaly score', 's1')],
      phase: [line(x, points.map((p) => p.phase_unbalance_pct ?? 0), 'Phase unbalance', 's2')],
    }
  }, [points, dark])

  if (IN_BROWSER) return (
    <section className="card">
      <h2>Multi-agent intelligence</h2>
      <p className="muted">The four-agent workflow runs on the local Python server. This browser-only build does not include it. Start the server version with <code>python -m twin.server</code> to run the agents.</p>
    </section>
  )

  const go = async () => {
    setBusy(true); setErr(null)
    try { setState(await api('agents/run', { use_llm: false })) }
    catch (e) { setErr(e.message) }
    finally { setBusy(false) }
  }

  if (!state) return (
    <section className="card">
      <h2>Multi-agent intelligence</h2>
      <p className="muted">While the simulation runs, the four specialist agents (diagnosis, prediction, simulation, maintenance planning) report automatically on the live twin state. They re-run on a new alert, a sensor status change, a phase-imbalance change and every 2 asset days. The workflow only reads the twin and simulates on copies; it does not change the asset.</p>
      <div className="row"><button className="primary" disabled={busy} onClick={go}>{busy ? 'Agents are working…' : 'Run now on current state'}</button><span className="muted">Press Start on the Live tab to begin live reports.</span></div>
      {err && <p className="err">{err}</p>}
    </section>
  )

  const d = state.diagnosis_result || {}, p = state.prediction_result || {}, s = state.simulation_results || {}, m = state.maintenance_result || {}, f = state.final_decision || {}
  const log = state.execution_log || [], routing = state.routing || []
  const entry = (a) => log.find((e) => e.agent === a) || {}
  const st = (a) => (state.agent_status || {})[a] ?? 'pending'
  const last = log[log.length - 1]
  const badSensors = Object.entries(d.sensor_reliability || {}).filter(([, v]) => !v.reliable).map(([k]) => k)
  const simRows = s.comparison?.alternatives || []
  const live = state.run_mode === 'live'
  const hasPhase = points.some((pt) => pt.phase_unbalance_pct != null)
  const recent = [...points].reverse().slice(0, 12)

  return <>
    <section className="card">
      <h2>Multi-agent intelligence {statusChip(state.workflow_status)} {live ? <Chip level="good">live</Chip> : <Chip level="warning">manual run</Chip>}</h2>
      <p className="muted">Run {state.run_id} · day {state.asset_day != null ? state.asset_day.toFixed(1) : '–'} · {state.timestamp ? new Date(state.timestamp).toLocaleTimeString() : ''} · {state.asset_id}</p>
      <p className="muted">{state.trigger}</p>
      <div className="row">
        <button className="primary" disabled={busy} onClick={go}>{busy ? 'Agents are working…' : 'Run now on current state'}</button>
        {last && <span className="muted">Current task: {last.task}</span>}
        <span className="muted">Orchestration {Number(state.orchestration_ms || 0).toFixed(0)} ms (overhead {Number(state.orchestration_overhead_ms || 0).toFixed(0)} ms)</span>
      </div>
      {err && <p className="err">{err}</p>}
      <p className="muted">This tab updates automatically every 1.5 s while the simulation runs. Agents re-run on new alerts, sensor changes, phase changes and every 2 asset days. They read the twin state and simulate on copies; the asset is not changed.</p>
    </section>

    <section className="card">
      <h2>Live agent trend <small className="muted">latest scenario, {points.length} report{points.length === 1 ? '' : 's'}</small></h2>
      {!charts ? <p className="muted">No live agent reports yet. Press Start on the Live tab to see reports and graphs as the simulation runs.</p> : (
        <>
          <div className="grid3">
            <Chart title="Agent-reported failure risk" note="% per live report" traces={charts.risk} y={{ range: [0, 103] }} x={{ title: 'Asset day' }} height={190} />
            <Chart title="Agent-reported RUL" note="days, median with 80% range" traces={charts.rul} y={{ range: [0, 370] }} x={{ title: 'Asset day' }} height={190} />
            <Chart title="Anomaly score at report time" note="alert level is 1" traces={charts.score} y={{ range: [0, Math.max(2, Math.ceil(Math.max(...points.map((pt) => pt.anomaly_score || 0)) * 1.15))] }} x={{ title: 'Asset day' }} limit={{ y: 1, name: 'Alert level' }} height={190} />
          </div>
          {hasPhase && <Chart title="Phase current unbalance" note="% of mean phase current, per live report" traces={charts.phase} y={{ rangemode: 'tozero' }} x={{ title: 'Asset day' }} height={170} />}
          <div className="scroll"><table>
            <thead><tr><th>Day</th><th>Trigger</th><th>Fault found</th><th>Recommended action</th><th className="r">Report ms</th></tr></thead>
            <tbody>{recent.map((pt) => (
              <tr key={pt.run_id}><td>{pt.asset_day?.toFixed(1)}</td><td>{pt.trigger?.replace(/^Live:\s*/, '')}</td><td>{pt.fault_type || 'No fault'} <span className="muted">({pt.category || '–'})</span></td><td>{pt.recommended_action || '–'}</td><td className="r">{Number(pt.orchestration_ms || 0).toFixed(0)}</td></tr>
            ))}</tbody>
          </table></div>
        </>
      )}
    </section>

    <section className="card">
      <h2>Agent status</h2>
      <div className="agent-grid">
        <div className="agent-card">
          <h3>Orchestrator {statusChip(state.workflow_status)}</h3>
          <p className="muted">{last?.task || 'LangGraph state graph'}</p>
          <p className="muted">{Number(state.orchestration_ms || 0).toFixed(0)} ms total</p>
        </div>
        {AGENTS.map(([id, label]) => {
          const e = entry(id), x = st(id)
          return (
            <div className="agent-card" key={id}>
              <h3>{label} {x === 'pending' ? <span className="muted">not needed</span> : statusChip(x)}</h3>
              <p className="muted">{x === 'pending' ? 'Skipped by the router for this state.' : (e.task || '')}</p>
              {x !== 'pending' && <p className="muted">{Number(e.duration_ms || 0).toFixed(1)} ms{e.error ? ' · ' + e.error : ''}</p>}
            </div>
          )
        })}
      </div>
    </section>

    <div className="grid2 even">
      <section className="card">
        <h2>Execution timeline</h2>
        {log.length === 0 ? <p className="muted">No execution events.</p> :
          <ol className="timeline">{log.map((e, i) => (
            <li key={i}>
              <b>{e.agent}</b> {statusChip(e.status)} <span className="muted">{Number(e.duration_ms || 0).toFixed(1)} ms</span>
              <div>{e.task}</div>
              {e.inputs?.references && <small>Received: {e.inputs.references.join(', ')}</small>}
              {e.error && <div className="err">{e.error}</div>}
            </li>
          ))}</ol>}
      </section>
      <section className="card">
        <h2>Agent-to-agent communication</h2>
        {routing.length === 0 ? <p className="muted">No routing messages.</p> :
          <ol className="timeline">{routing.map((r, i) => <li key={i}>{r}</li>)}</ol>}
        <p className="muted">Agents pass validated structured results through the shared state. The router chooses the next agent from the diagnosis category and each agent's status.</p>
        {state.errors?.length > 0 && <><h2>Errors</h2><ul>{state.errors.map((e, i) => <li key={i} className="err">{e}</li>)}</ul></>}
        <details><summary>Full run trace (JSON)</summary><pre className="trace">{JSON.stringify({ run_id: state.run_id, run_mode: state.run_mode, trigger: state.trigger, asset_day: state.asset_day, workflow_status: state.workflow_status, agent_status: state.agent_status, routing, errors: state.errors, final_decision: f }, null, 1)}</pre></details>
      </section>
    </div>

    <div className="grid2 even">
      <section className="card">
        <h2>Diagnosis Agent result</h2>
        {st('diagnosis') !== 'completed' ? <p className="muted">Diagnosis did not complete. {d.limitations?.join(' ') || ''}</p> : <>
          <p><b>{d.fault_type || 'No fault detected'}</b> <span className="muted">({d.category})</span></p>
          <p className="muted">Severity {d.severity} · confidence {pct(d.confidence)}{d.affected_component ? ` · affected component ${d.affected_component}` : ''}{d.affected_phase ? ` · affected phase ${d.affected_phase}` : ''}</p>
          {d.evidence?.length > 0 && <ul>{d.evidence.map((x, i) => <li key={i}>{x}</li>)}</ul>}
          {badSensors.length > 0 && <p className="muted">Unreliable sensors: {badSensors.join(', ')}</p>}
          {d.limitations?.length > 0 && <small>{d.limitations.join(' ')}</small>}
        </>}
      </section>
      <section className="card">
        <h2>Prediction Agent result</h2>
        {st('prediction') !== 'completed' ? <p className="muted">{d.category === 'none' ? 'Not needed: no abnormality was found.' : 'Prediction did not complete.'}</p> : <>
          <p className="muted">Failure risk 7 days {pct(p.failure_risk?.['7d'])} · 14 days {pct(p.failure_risk?.['14d'])} · 30 days {pct(p.failure_risk?.['30d'])}</p>
          <p><b>RUL {days(p.rul_estimate)} days</b>{p.rul_range && <span className="muted"> (80% range {days(p.rul_range[0])} to {days(p.rul_range[1])})</span>}{p.highest_risk_component ? ` · highest risk: ${p.highest_risk_component}` : ''}</p>
          {p.contributing_factors?.length > 0 && <ul>{p.contributing_factors.map((x, i) => <li key={i}>{x}</li>)}</ul>}
          <small>{p.model_version} {p.limitations?.join(' ')}</small>
        </>}
      </section>
    </div>

    <div className="grid2 even">
      <section className="card">
        <h2>Simulation Agent result</h2>
        {st('simulation') === 'pending' ? <p className="muted">Not run for this workflow.</p> : s.status !== 'completed' ? <p className="muted">Simulation did not complete. {s.limitations?.join(' ') || ''}</p> : <>
          <p className="muted">Baseline: failure risk {pct(s.baseline_results?.p_fail)}, peak hot spot {Number(s.baseline_results?.peak_hotspot_c || 0).toFixed(0)} °C · scenario {s.scenario_id} · {Number(s.execution_time_ms || 0).toFixed(0)} ms</p>
          <div className="scroll"><table>
            <thead><tr><th>Alternative</th><th className="r">Failure risk</th><th className="r">RUL, days</th><th className="r">Peak hot spot</th><th className="r">Δ risk</th></tr></thead>
            <tbody>{(s.alternative_results || []).map((a, i) => {
              const row = simRows.find((r) => r.name === a.name)
              return <tr key={i}><td>{a.name}</td><td className="r">{pct(a.p_fail)}</td><td className="r">{days(a.rul_days?.p50)}</td><td className="r">{Number(a.peak_hotspot_c).toFixed(0)} °C</td><td className="r">{row ? (row.delta_p_fail > 0 ? '+' : '') + (100 * row.delta_p_fail).toFixed(1) + '%' : '–'}</td></tr>
            })}</tbody>
          </table></div>
          {s.comparison && <p className="muted">Target component: {s.comparison.target_component} · best by risk: {s.comparison.best_by_failure_risk} · best by health: {s.comparison.best_by_target_health}</p>}
          {s.limitations?.length > 0 && <small>{s.limitations.join(' ')}</small>}
        </>}
      </section>
      <section className="card">
        <h2>Maintenance Planning Agent result</h2>
        {st('maintenance') !== 'completed' ? <p className="muted">Maintenance planning did not complete. {m.limitations?.join(' ') || ''}</p> : <>
          <p><b>{m.recommended_action}</b> <span className="muted">· priority {m.priority} · review {m.review_status}</span></p>
          {m.title && <p>{m.title}</p>}
          <p className="muted">Evidence class: {m.assessment?.evidence_class} · approval required: {m.approval_required ? 'yes' : 'no'} · executed: {m.executed ? 'yes' : 'no'}</p>
          {m.reasoning?.length > 0 && <ul>{m.reasoning.map((x, i) => <li key={i}>{x}</li>)}</ul>}
          {m.expected_benefit && <p className="muted">{m.expected_benefit}</p>}
          <small>{m.limitations?.join(' ')}</small>
        </>}
      </section>
    </div>

    <section className="card">
      <h2>Final engineering recommendation {f.review_status && <span className="muted">· review {f.review_status}</span>}</h2>
      <p className="lead">{f.recommended_action || 'No action produced'}</p>
      <p className="muted">Priority {f.priority} · evidence {f.evidence_class || '–'} · agents used: {(f.agents_used || []).join(', ') || 'none'}{f.awaiting_engineer_review ? ' · awaiting engineer approval' : ''}{f.partial ? ' · partial result' : ''}</p>
      {f.reasoning?.length > 0 && <ul>{f.reasoning.map((x, i) => <li key={i}>{x}</li>)}</ul>}
      <p className="muted">Nothing is executed automatically. Approve, reject or modify maintenance plans in the Live tab through the existing engineer review flow.</p>
    </section>
  </>
}
