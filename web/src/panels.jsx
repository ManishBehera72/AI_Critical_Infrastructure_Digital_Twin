import { useEffect, useMemo, useState } from 'react'
import { api, upload, LEVEL, pct, days, num } from './api.js'
import { Chart, line, band, useTheme } from './Chart.jsx'

export const Chip = ({ level, children }) => <span className={`chip lv-${level}`}><i>{LEVEL[level].icon}</i>{children ?? LEVEL[level].label}</span>
const run = (fn, fail) => async (...a) => { try { fail(null); return await fn(...a) } catch (e) { fail(e.message) } }

export function Tiles({ snap }) {
  const f = snap.forecast, worst = snap.components.reduce((a, b) => (a.health < b.health ? a : b))
  const T = ({ label, value, sub }) => <div className="tile"><span>{label}</span><b>{value}</b><small>{sub}</small></div>
  return (
    <div className="tiles">
      <T label="Asset health" value={worst.health.toFixed(0) + '%'} sub={`Weakest component: ${worst.id}`} />
      <T label="Remaining useful life" value={days(f.rul[1]) + ' days'} sub={f.rul[0] >= 365 ? 'No degradation evident' : `80% range ${days(f.rul[0])} to ${days(f.rul[2])}`} />
      <T label="Failure risk, 14 days" value={pct(f.p_fail[14])} sub={`7 days ${pct(f.p_fail[7])}, 30 days ${pct(f.p_fail[30])}`} />
      <T label="Anomaly score" value={snap.score.toFixed(2)} sub="Alert level is 1.00, if it persists" />
      <T label="Confidence" value={pct(snap.confidence)} sub={snap.context_bad.length ? 'Missing: ' + snap.context_bad.join(', ') : snap.confidence > 0.95 ? 'All signals usable' : 'Some signals are excluded'} />
    </div>
  )
}

export function Diagnosis({ snap, meta }) {
  const a = snap.alert
  const name = (id) => meta.components.find((c) => c.id === id)?.name
  if (!a) return <section className="card"><h2>Diagnosis</h2><p className="muted">No abnormal asset behaviour. Readings match what this load and weather should produce.</p></section>
  const c = snap.components.find((x) => x.id === a.component)
  return (
    <section className="card">
      <h2>Diagnosis <Chip level={c.level === 'good' ? 'warning' : c.level} /></h2>
      <p><b>{meta.components.find((x) => x.id === a.component).mode}</b><br /><span className="muted">Likelihood {pct(c.prob)}, first alert on day {a.day.toFixed(1)}</span></p>
      <table><thead><tr><th>Main signals</th><th className="r">Off expected</th><th className="r">Share</th></tr></thead>
        <tbody>{a.contributions.map((s) => <tr key={s.sensor}><td>{s.label}</td><td className="r">{s.deviation > 0 ? '+' : '−'}{num(Math.abs(s.deviation))} {s.unit}</td><td className="r">{pct(s.share)}</td></tr>)}</tbody></table>
      {a.paths.map((p, i) => <p key={i} className="path">{name(p.cause)} → {name(p.effect)} <span className="muted">({p.observed ? 'damage seen in both' : 'at risk next'}): {p.mechanism}</span></p>)}
    </section>
  )
}

export function Recommendation({ snap }) {
  const r = snap.recommendation
  const [who, setWho] = useState(''), [note, setNote] = useState(''), [err, setErr] = useState(null)
  const [edit, setEdit] = useState(null)
  useEffect(() => { setEdit(null); setErr(null) }, [r?.id])
  if (!r) return null
  const send = run((decision, extra = {}) => api('decision', { id: r.id, decision, engineer: who, note, ...extra }), setErr)
  const level = { high: 'critical', medium: 'serious', low: 'warning', none: 'good' }[r.urgency]
  const open = r.status === 'open' || r.status === 'rejected earlier'
  return (
    <section className="card rec">
      <h2>Recommendation <Chip level={level}>{{ high: 'Act now', medium: 'Plan', low: 'Check', none: 'None needed' }[r.urgency]}</Chip></h2>
      <p className="lead">{r.title}</p>
      <ul>{r.reasons.map((x) => <li key={x}>{x}</li>)}</ul>
      {r.options.length > 0 && <details><summary>Options compared (cost in ₹ lakh, illustrative)</summary>
        <table><thead><tr><th>Repair</th><th className="r">Load</th><th className="r">Failure risk, 45 d</th><th className="r">Expected cost</th></tr></thead>
          <tbody>{[...r.options.slice(0, 5), r.do_nothing].map((o, i) => <tr key={i}><td>{o.day == null ? 'No repair' : `Day ${o.day}`}</td><td className="r">{pct(o.load)}</td><td className="r">{pct(o.p_fail)}</td><td className="r">{o.cost.toFixed(1)}</td></tr>)}</tbody></table></details>}
      {snap.work_orders.map((o, i) => <p key={i} className="path">Scheduled: {o.kind} {o.component ?? 'asset'} in {Math.max(o.in_days, 0).toFixed(1)} days</p>)}
      {open ? <>
        <div className="row"><input placeholder="Engineer name" aria-label="Engineer name" value={who} onChange={(e) => setWho(e.target.value)} />
          <input placeholder="Note (optional)" aria-label="Note" value={note} onChange={(e) => setNote(e.target.value)} /></div>
        {edit && <div className="row">
          <label>Action <select value={edit.action} onChange={(e) => setEdit({ ...edit, action: e.target.value })}>
            <option value="continue">Continue</option><option value="inspect">Inspect</option><option value="reduce_load">Reduce load</option><option value="maintain">Maintain</option></select></label>
          <label>In days <input type="number" min="0" max="120" value={edit.day} onChange={(e) => setEdit({ ...edit, day: e.target.value })} /></label>
          <label>Load % <input type="number" min="30" max="120" value={edit.load} onChange={(e) => setEdit({ ...edit, load: e.target.value })} /></label></div>}
        <div className="row">
          {!edit && <button className="primary" disabled={!who.trim()} onClick={() => send('approve')}>Approve</button>}
          {edit ? <button className="primary" disabled={!who.trim()} onClick={() => send('modify', { action: edit.action, day: +edit.day, load: edit.load / 100 })}>Save changed plan</button>
            : <button onClick={() => setEdit({ action: r.action, day: r.day ?? 0, load: Math.round(r.load * 100) })}>Modify</button>}
          {edit ? <button onClick={() => setEdit(null)}>Cancel</button> : <button disabled={!who.trim()} onClick={() => send('reject')}>Reject</button>}
          {!who.trim() && <span className="muted">Enter a name to decide</span>}
        </div></> : r.status !== 'none' && <p className="muted">Status: {r.status}</p>}
      {err && <p className="err">{err}</p>}
    </section>
  )
}

export function Sensors({ snap, meta, pick, setPick }) {
  return (
    <section className="card"><h2>Live signals</h2>
      <div className="scroll"><table><thead><tr><th>Signal</th><th className="r">Measured</th><th className="r">Expected</th><th className="r">Deviation (σ)</th><th>Sensor</th></tr></thead>
        <tbody>{snap.sensors.map((s, i) => <tr key={s.id} className={pick === i ? 'on' : ''} onClick={() => setPick(i)}>
          <td><button className="link" aria-pressed={pick === i}>{meta.sensors[i].label}</button></td><td className="r">{num(s.value)} {meta.sensors[i].unit}</td><td className="r">{num(s.expected)}</td>
          <td className="r">{s.status === 'ok' ? s.z.toFixed(1) : '–'}</td><td>{s.status === 'ok' ? <span className="muted">OK</span> : <Chip level="warning">{s.status}</Chip>}</td></tr>)}</tbody></table></div>
    </section>
  )
}

export function Events({ snap }) {
  return <section className="card"><h2>Events</h2><ol className="events">{snap.events.map((e, i) => (
    <li key={snap.events.length - i}><time>Day {e.day.toFixed(1)}</time><Chip level={{ info: 'good', sensor: 'warning' }[e.level] ?? e.level}>{{ info: 'Info', sensor: 'Sensor' }[e.level] ?? LEVEL[e.level].label}</Chip>
      <div>{e.text}{e.factors.length > 0 && <small>{e.factors.join('. ')}</small>}</div></li>))}</ol></section>
}

export function TestBench({ snap, meta }) {
  const [comp, setComp] = useState('cooling'), [d, setD] = useState(30), [sen, setSen] = useState('winding_temp'), [mode, setMode] = useState('stuck'), [msg, setMsg] = useState(null)
  if (!snap.live) return <section className="card"><h2>Fault injection</h2><p className="muted">Not available for recordings. Choose a simulator scenario to inject faults.</p></section>
  const send = run(async (kind, args, text) => { await api('inject', { kind, args }); setMsg(text) }, setMsg)
  const c = snap.conditions
  return (
    <section className="card"><h2>Fault injection</h2><p className="muted">For the judge or tester. The twin is not told about any of this.</p>
      <div className="row"><label>Component <select value={comp} onChange={(e) => setComp(e.target.value)}>{meta.components.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}</select></label>
        <label>Fails in days <input type="number" min="3" max="365" value={d} onChange={(e) => setD(e.target.value)} /></label>
        <button onClick={() => send('degrade', { component: comp, days: +d }, 'Slow degradation started')}>Start degradation</button>
        <button onClick={() => send('sudden', { component: comp, amount: 0.4 }, 'Sudden damage applied')}>Sudden damage</button></div>
      <div className="row"><label>Sensor <select value={sen} onChange={(e) => setSen(e.target.value)}>{meta.sensors.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select></label>
        <label>Fault <select value={mode} onChange={(e) => setMode(e.target.value)}>{meta.sensor_faults.map((x) => <option key={x}>{x}</option>)}</select></label>
        <button onClick={() => send('sensor', { sensor: sen, mode }, 'Sensor fault applied')}>Break sensor</button>
        <button onClick={() => send('sensor', { sensor: sen, mode: 'repair' }, 'Sensor repaired')}>Repair sensor</button></div>
      <Slider label="Load" value={c.load_mult} min={0.4} max={1.6} step={0.05} show={(v) => Math.round(v * 100) + '%'} commit={(v) => send('conditions', { load_mult: v }, 'Load changed')} />
      <Slider label="Ambient" value={c.ambient_offset} min={-10} max={12} step={1} show={(v) => (v > 0 ? '+' : '') + v + ' °C'} commit={(v) => send('conditions', { ambient_offset: v }, 'Weather changed')} />
      <label className="check"><input type="checkbox" checked={c.rain} onChange={(e) => send('conditions', { rain: e.target.checked }, 'Weather changed')} /> Heavy rain</label>
      {msg && <p className="muted" role="status">{msg}</p>}
    </section>
  )
}

function Slider({ label, value, min, max, step, show, commit, live }) {
  const [v, set] = useState(value)
  useEffect(() => set(value), [value])
  const done = () => v !== value && commit(v)
  return <label className="slider"><span>{label}</span><input type="range" {...{ min, max, step }} value={v} onChange={(e) => { set(+e.target.value); live && commit(+e.target.value) }} onPointerUp={done} onKeyUp={done} /><output>{show(v)}</output></label>
}

const SLOTS = ['s1', 's2', 's3', 's4']
export function WhatIf({ snap, meta }) {
  const dark = useTheme()
  const weakest = snap.alert?.component ?? 'cooling'
  const [s, set] = useState({ load: 1.25, amb: 0, comp: weakest, dmg: 0, fix: '', day: 7, horizon: 30, rain: false })
  const [res, setRes] = useState(null), [busy, setBusy] = useState(false), [err, setErr] = useState(null), [check, setCheck] = useState(false)
  const up = (k) => (v) => set((o) => ({ ...o, [k]: v }))
  const base = { horizon_days: s.horizon }
  const mine = { ...base, name: 'Your scenario', load_mult: s.load, ambient_offset: s.amb, heavy_rain: s.rain, extra_damage: s.dmg ? { [s.comp]: s.dmg } : {}, maintain: s.fix || null, maintain_day: s.day }
  const go = run(async (list) => { setBusy(true); try { setRes({ day: snap.day, list: await api('whatif', { scenarios: list, check_truth: check && snap.live }) }) } finally { setBusy(false) } }, setErr)
  const own = () => go([{ ...base, name: 'Continue as now' }, mine])
  const four = () => go([{ ...base, name: 'Continue as now' }, { ...base, name: 'Load +25%', load_mult: 1.25 },
    { ...base, name: `Repair ${weakest} on day 3`, maintain: weakest, maintain_day: 3 }, { ...base, name: `Repair ${weakest} on day 14`, maintain: weakest, maintain_day: 14 }])
  const charts = useMemo(() => res && {
    health: res.list.flatMap((r, i) => [...band(r.t, r.health.map((h) => h[0]), r.health.map((h) => h[2]), SLOTS[i]), line(r.t, r.health.map((h) => h[1]), r.scenario.name, SLOTS[i]),
      ...(r.truth ? [line(r.truth.t, r.truth.health, r.scenario.name + ' (true)', SLOTS[i], { showlegend: false, line: { dash: 'dot' } })] : [])]),
    risk: res.list.map((r, i) => line(r.t, r.risk.map((v) => 100 * v), r.scenario.name, SLOTS[i])),
  }, [res, dark])
  return (
    <div className="grid2">
      <section className="card"><h2>Scenario</h2><p className="muted">Runs on a copy of the twin. The live state does not change.</p>
        <Slider live label="Load" value={s.load} min={0.4} max={1.6} step={0.05} show={(v) => Math.round(v * 100) + '%'} commit={up('load')} />
        <Slider live label="Ambient" value={s.amb} min={-10} max={12} step={1} show={(v) => (v > 0 ? '+' : '') + v + ' °C'} commit={up('amb')} />
        <Slider live label="Horizon" value={s.horizon} min={7} max={90} step={1} show={(v) => v + ' days'} commit={up('horizon')} />
        <div className="row"><label>Component <select value={s.comp} onChange={(e) => up('comp')(e.target.value)}>{meta.components.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label></div>
        <Slider live label="Health loss" value={s.dmg} min={0} max={0.8} step={0.05} show={(v) => '−' + Math.round(v * 100) + '%'} commit={up('dmg')} />
        <div className="row"><label>Repair <select value={s.fix} onChange={(e) => up('fix')(e.target.value)}><option value="">None</option>{meta.components.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label></div>
        {s.fix && <Slider live label="Repair after" value={s.day} min={0} max={60} step={1} show={(v) => v + ' days'} commit={up('day')} />}
        <label className="check"><input type="checkbox" checked={s.rain} onChange={(e) => up('rain')(e.target.checked)} /> Heavy rain</label>
        {snap.live && <label className="check"><input type="checkbox" checked={check} onChange={(e) => setCheck(e.target.checked)} /> Also show the simulator's true outcome (evaluation)</label>}
        <div className="row"><button className="primary" disabled={busy} onClick={own}>Run scenario</button><button disabled={busy} onClick={four}>Compare four plans</button></div>
        {err && <p className="err">{err}</p>}
      </section>
      <div>
        {!res && <section className="card empty"><p className="muted">Set a scenario and run it, or compare four standard plans.</p></section>}
        {res && <>
          <section className="card"><h2>Comparison <small className="muted">from day {res.day.toFixed(1)}</small></h2><div className="scroll"><table>
            <thead><tr><th>Scenario</th><th className="r">Failure risk</th><th className="r">RUL, days (80% range)</th><th className="r">Peak hot spot</th><th className="r">Paper ageing</th>{res.list[0].truth && <th className="r">True outcome</th>}</tr></thead>
            <tbody>{res.list.map((r, i) => <tr key={i}><td><span className="key" style={{ background: `var(--${SLOTS[i]})` }} />{r.scenario.name}</td><td className="r">{pct(r.p_fail)}</td><td className="r">{days(r.rul[1])}{r.rul[0] < 365 && ` (${days(r.rul[0])}–${days(r.rul[2])})`}</td><td className="r">{r.peak_hotspot.toFixed(0)} °C</td><td className="r">{r.ageing_days.toFixed(1)} days</td>
              {r.truth && <td className="r">{r.truth.failed_day ? `failed day ${r.truth.failed_day.toFixed(1)}` : `health ${r.truth.health.at(-1).toFixed(0)}%`}</td>}</tr>)}</tbody></table></div>
            <p className="muted">Paper ageing: life used over the horizon, in days at the rated 98 °C hot spot. Computed in {Math.max(...res.list.map((r) => r.ms)).toFixed(0)} ms per scenario.</p></section>
          <section className="card"><Chart title="Health of the weakest component" note={'%, median with 80% range' + (res.list[0].truth ? '. Dotted: true outcome' : '')} traces={charts.health} height={270} y={{ range: [0, 102] }} x={{ title: 'Days from now' }} />
            <Chart title="Chance that the asset has failed" note="%" traces={charts.risk} height={210} y={{ range: [0, 102] }} x={{ title: 'Days from now' }} /></section></>}
      </div>
    </div>
  )
}

export function Performance() {
  const [r, setR] = useState(null), [err, setErr] = useState(null)
  const dark = useTheme()
  useEffect(() => { api('results').then(setR, (e) => setErr(e.message)) }, [])
  const t = useMemo(() => {
    if (!r) return null
    const b = r.prediction.reliability_14d, m = Object.entries(r.prediction.rul_mae_by_life)
    const bar = (x, y, n, c) => ({ type: 'bar', x, y, name: n, width: 0.45, marker: { color: getComputedStyle(document.documentElement).getPropertyValue('--' + c), cornerradius: 4 }, hovertemplate: '%{y:.1f}' })
    return {
      cal: [line([0, 100], [0, 100], 'Perfect', 'axis'), line(b.map((x) => 100 * x.predicted), b.map((x) => 100 * x.observed), 'Twin', 's1', { mode: 'lines+markers', marker: { size: 9 } })],
      rul: [bar(m.map((x) => x[0].replace('%', '')), m.map((x) => x[1]), 'Error', 's1')],
      cost: [bar(Object.keys(r.policies), Object.values(r.policies).map((x) => x.mean_cost_lakh), 'Cost', 's1')],
    }
  }, [r, dark])
  if (err) return <section className="card"><p className="err">{err}</p></section>
  if (!r) return null
  const d = r.detection, p = r.prediction, f = r.fixed_limits
  const goals = [
    ['Anomaly detection F1', '0.85 or higher', d.f1.toFixed(2), d.f1 >= 0.85],
    ['False alarms, share of normal time', 'below 5%', (100 * d.false_alarm_time).toFixed(1) + '%', d.false_alarm_time < 0.05],
    ['Fault localisation', '80% or higher', pct(d.localisation), d.localisation >= 0.8],
    ['Warned before failure', '90% or more of failures', `${pct(d.warned)} of ${d.failures}`, d.warned >= 0.9],
    ['RUL error at half life (median)', 'within 20%', pct(p.rul_error_half_median), p.rul_error_half_median <= 0.2],
    ['Update time per reading (median)', 'under 1 s', r.state.update_ms_median.toFixed(2) + ' ms', r.state.update_ms_median < 1000],
    ['What-if response (slowest)', 'under 3 s', r.whatif.ms_max.toFixed(0) + ' ms', r.whatif.ms_max < 3000],
  ]
  return <>
    <section className="card"><h2>Measured on unseen units</h2>
      <p className="muted">{d.episodes.asset} fault, {d.episodes.healthy} healthy and {d.episodes.sensor} sensor-fault episodes. Seeds {r.seeds}. All data is synthetic, so this does not show accuracy on a real transformer.</p>
      <div className="scroll"><table><thead><tr><th>Measure</th><th>Goal</th><th className="r">Result</th><th>Goal met</th></tr></thead><tbody>{goals.map((g) => <tr key={g[0]}><td>{g[0]}</td><td>{g[1]}</td><td className="r">{g[2]}</td><td><Chip level={g[3] ? 'good' : 'serious'}>{g[3] ? 'Yes' : 'No'}</Chip></td></tr>)}</tbody></table></div></section>
    <div className="grid3">
      <section className="card"><Chart title="RUL error by stage of degradation" note="mean absolute error, days" traces={t.rul} x={{ title: 'Degradation period elapsed, %', type: 'category', tickangle: 0 }} y={{ rangemode: 'tozero' }} /></section>
      <section className="card"><Chart title="Is the 14-day risk honest?" note="observed vs predicted failure, %" traces={t.cal} x={{ title: 'Predicted, %', range: [0, 102] }} y={{ range: [0, 105] }} /></section>
      <section className="card"><Chart title="Mean cost by maintenance policy" note="₹ lakh per unit, 120 days, illustrative costs" traces={t.cost} x={{ title: '' }} y={{ rangemode: 'tozero' }} /></section>
    </div>
    <div className="grid3">
      <Facts title="Detection" rows={[['Precision', d.precision.toFixed(2)], ['Recall', d.recall.toFixed(2)], ['Median detection time', d.detection_days.toFixed(1) + ' days'], ['Median damage at first alert', pct(d.damage_at_alert)], ['Median warning before failure', d.lead_days[1].toFixed(0) + ' days'], ['Fixed-limit alarms, F1', f.f1.toFixed(2)]]} />
      <Facts title="Prediction and what-if" rows={[['RUL within 20% at half life', pct(p.rul_half_within_20) + ' of runs'], ['80% range contains true RUL', pct(p.rul_interval80_coverage)], ['Component health error', (100 * p.damage_mae).toFixed(1) + ' points'], ['Brier score, 14 days', `${p.brier_14d.toFixed(3)} (no skill ${p.brier_14d_no_skill.toFixed(3)})`], ['What-if health error, 14 days', r.whatif.health_mae.toFixed(1) + ' points'], ['Load effect in right direction', pct(r.whatif.direction_correct)]]} />
      <Facts title="Sensor faults" rows={[['Detected', pct(r.sensors.detected)], ['Right sensor named', pct(r.sensors.correct_sensor)], ['Median time to detect', r.sensors.median_hours.toFixed(1) + ' h'], ['Asset alert raised', pct(r.sensors.mistaken_for_asset_fault)], ['Same, sensor checks off', pct(r.sensors.without_sensor_checks)], ['Good sensor excluded', pct(r.sensors.good_sensor_wrongly_excluded) + ' of runs']]} />
    </div>
  </>
}
const Facts = ({ title, rows }) => <section className="card"><h2>{title}</h2><table><tbody>{rows.map((r) => <tr key={r[0]}><td>{r[0]}</td><td className="r">{r[1]}</td></tr>)}</tbody></table></section>

export function Records({ snap }) {
  const [r, setR] = useState(null)
  useEffect(() => { api('records').then(setR, () => {}) }, [snap.version, snap.events.length, snap.recommendation?.status])
  if (!r) return null
  const day = (d) => (d < 0 ? `${Math.round(-d)} days before start` : 'Day ' + d.toFixed(1))
  return <div className="grid2 even">
    <section className="card"><h2>Maintenance history</h2><table><thead><tr><th>When</th><th>Component</th><th>Type</th><th>Note</th></tr></thead><tbody>{r.maintenance.map((m, i) => <tr key={i}><td>{day(m.day)}</td><td>{m.component}</td><td>{m.kind}</td><td>{m.note}</td></tr>)}</tbody></table></section>
    <section className="card"><h2>Engineer decisions</h2>{r.decisions.length === 0 ? <p className="muted">No decisions yet.</p> :
      <table><thead><tr><th>When</th><th>Engineer</th><th>Decision</th><th>Recommendation</th><th>Note</th></tr></thead><tbody>{r.decisions.map((m) => <tr key={m.id}><td>{day(m.day)}</td><td>{m.engineer}</td><td>{m.decision}</td><td>{JSON.parse(m.recommendation).title}</td><td>{m.note}</td></tr>)}</tbody></table>}</section></div>
}

export function Controls({ snap, meta }) {
  const [sc, setSc] = useState(snap.scenario), [seed, setSeed] = useState(42), [err, setErr] = useState(null)
  const act = run((b) => api('control', b), setErr)
  const current = snap.live ? snap.scenario : meta.replays.find((f) => 'replay: ' + f.replace('.csv', '') === snap.scenario) ?? 'normal'
  useEffect(() => setSc(current), [snap.version, current])
  const load = () => (sc.endsWith('.csv') ? act({ action: 'replay', file: sc }) : act({ action: 'reset', scenario: sc, seed: +seed }))
  return <div className="controls">
    <button className="primary" disabled={!!snap.finished} onClick={() => act({ action: snap.running ? 'pause' : 'start' })}>{snap.running ? 'Pause' : 'Start'}</button>
    <label>Speed <select value={snap.speed} onChange={(e) => act({ action: 'speed', speed: +e.target.value })}>{[[4, '1 hour/s'], [16, '4 hours/s'], [48, '12 hours/s'], [96, '1 day/s'], [288, '3 days/s']].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
    <label>Scenario <select value={sc} onChange={(e) => setSc(e.target.value)}><optgroup label="Simulator">{meta.scenarios.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}</optgroup><optgroup label="Recordings">{meta.replays.map((f) => <option key={f}>{f}</option>)}</optgroup></select></label>
    <label>Seed <input type="number" min="0" max="1000000" value={seed} onChange={(e) => setSeed(e.target.value)} /></label>
    <button onClick={load}>Load</button>
    <label className="file">Replay CSV<input type="file" accept=".csv" onChange={(e) => { const f = e.target.files[0]; e.target.value = ''; f && run(upload, setErr)(f) }} /></label>
    {err && <span className="err">{err}</span>}
  </div>
}
