import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api, subscribe, IN_BROWSER } from './api.js'
import { Chart, line, band, useTheme } from './Chart.jsx'
import Transformer from './Transformer.jsx'
import { Agents } from './Agents.jsx'
import { Chip, Tiles, Diagnosis, Recommendation, Sensors, Events, TestBench, WhatIf, Performance, Records, Controls } from './panels.jsx'
import './style.css'

const RANK = ['good', 'warning', 'serious', 'critical']

function useLive() {
  const [snap, setSnap] = useState(null), [online, setOnline] = useState(true), [boot, setBoot] = useState('Connecting to the twin…')
  const hist = useRef([])
  useEffect(() => subscribe((e) => {
    if (e.snap) {
      const s = e.snap
      if (s.reset) hist.current = []
      if (s.history.length) hist.current = [...hist.current, ...s.history]
      setOnline(true); setSnap(s)
    } else if (e.offline) { setOnline(false); setBoot('Cannot reach the twin server. Retrying…') }
    else setBoot(e.status ?? `The twin could not start: ${e.failed}. Reload the page to try again.`)
  }), [])
  return [snap, hist.current, online, boot]
}

function Live({ snap, hist, meta }) {
  const dark = useTheme()
  const [comp, setComp] = useState(null), [pick, setPick] = useState(5), [truth, setTruth] = useState(false)
  const ci = meta.components.findIndex((c) => c.id === (comp ?? snap.alert?.component ?? 'cooling'))
  const c = meta.components[ci], m = meta.sensors[pick]
  const h = useMemo(() => { const n = Math.ceil(hist.length / 700); return hist.filter((_, i) => i % n === 0 || i === hist.length - 1) }, [hist])
  const t = useMemo(() => {
    const x = h.map((r) => r.d), hasTruth = truth && h[0]?.th
    return {
      sig: [line(x, h.map((r) => r.y[pick]), 'Measured', 's1'), line(x, h.map((r) => r.x[pick]), 'Expected if healthy', 's2')],
      health: [...band(x, h.map((r) => Math.max(0, r.h[ci] - 1.28 * r.sd[ci])), h.map((r) => Math.min(100, r.h[ci] + 1.28 * r.sd[ci])), 's1'), line(x, h.map((r) => r.h[ci]), 'Twin estimate', 's1'),
        ...(hasTruth ? [line(x, h.map((r) => r.th[ci]), 'Ground truth', 's3')] : [])],
      score: [line(x, h.map((r) => r.s), 'Anomaly score', 's1')],
      rul: [...band(x, h.map((r) => Math.min(r.rul[0], 120)), h.map((r) => Math.min(r.rul[2], 120)), 's1'), line(x, h.map((r) => Math.min(r.rul[1], 120)), 'RUL', 's1')],
      risk: [line(x, h.map((r) => 100 * r.p), 'Risk', 's1')],
    }
  }, [h, pick, ci, truth, dark])
  return <>
    <Tiles snap={snap} />
    <div className="grid2 live">
      <section className="card"><h2>Transformer state</h2><Transformer snap={snap} selected={c.id} onSelect={setComp} />
        <p className="legend">{RANK.map((l) => <Chip key={l} level={l} />)}<span className="muted">Percentages are estimated health. Select a part to see its trend.</span></p></section>
      <div><Recommendation snap={snap} /><Diagnosis snap={snap} meta={meta} /></div>
    </div>
    <div className="grid3">
      <section className="card"><Chart title={`${c.name} health`} note="%, with 80% range" traces={t.health} y={{ range: [0, 103] }} />{h[0]?.th && <label className="check"><input type="checkbox" checked={truth} onChange={(e) => setTruth(e.target.checked)} /> Compare with ground truth (evaluation only)</label>}</section>
      <section className="card"><Chart title="Remaining useful life" note="days, capped at 120, 80% range" traces={t.rul} y={{ range: [0, 124] }} /></section>
      <section className="card"><Chart title="Failure risk within 14 days" note="%" traces={t.risk} y={{ range: [0, 103] }} /></section>
    </div>
    <div className="grid2 even">
      <Sensors snap={snap} meta={meta} pick={pick} setPick={setPick} />
      <section className="card"><Chart title={m.label} note={m.unit} traces={t.sig} height={240} /><Chart title="Anomaly score" note="after allowing for load and weather" traces={t.score} height={170} limit={{ y: 1, name: 'Alert level' }} y={{ rangemode: 'tozero' }} /></section>
    </div>
    <div className="grid2 even"><Events snap={snap} /><TestBench snap={snap} meta={meta} /></div>
  </>
}

function App() {
  const [snap, hist, online, boot] = useLive()
  const [meta, setMeta] = useState(null), [tab, setTab] = useState('Live')
  useEffect(() => { api('meta').then(setMeta) }, [])
  if (!snap || !meta) return <div className="boot"><h1>Transformer Digital Twin</h1><p role="status">{boot}</p></div>
  const worst = RANK[Math.max(...snap.components.map((c) => RANK.indexOf(c.level)))]
  return <>
    <header>
      <div className="title"><h1>Transformer Digital Twin</h1><span className="muted">{meta.asset}</span></div>
      <div className="now"><Chip level={worst} /><b>Day {Math.floor(snap.day)}, {String(Math.floor(snap.hour)).padStart(2, '0')}:00</b><span className="muted">{meta.scenarios.find((s) => s.id === snap.scenario)?.label ?? snap.scenario}</span></div>
      <Controls snap={snap} meta={meta} />
      <nav>{['Live', 'What-if', 'Agents', 'Performance', 'Records'].map((x) => <button key={x} aria-current={tab === x ? 'page' : undefined} onClick={() => setTab(x)}>{x === 'Agents' ? 'Multi-Agent' : x}</button>)}</nav>
    </header>
    <main>
      {!online && <p className="banner lv-warning">▲ Connection lost. Showing the last known state.</p>}
      {snap.finished && <p className="banner lv-critical">■ {snap.finished}</p>}
      {IN_BROWSER && tab === 'Records' && <p className="muted">This twin runs privately in your browser. Reloading the page clears its records.</p>}
      {tab === 'Live' && <Live snap={snap} hist={hist} meta={meta} />}
      {tab === 'What-if' && <WhatIf snap={snap} meta={meta} />}
      {tab === 'Agents' && <Agents />}
      {tab === 'Performance' && <Performance />}
      {tab === 'Records' && <Records snap={snap} />}
    </main>
  </>
}

createRoot(document.getElementById('root')).render(<App />)
