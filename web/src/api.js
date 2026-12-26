// Two ways to reach the twin: the FastAPI server, or (static build) a worker that runs Python in this browser.
export const IN_BROWSER = import.meta.env.VITE_TWIN === 'browser'
const MAX_UPLOAD = 20e6

let worker, nextId = 1
const waiting = new Map(), listeners = new Set()
if (IN_BROWSER) {
  worker = new Worker(new URL('./twin.worker.js', import.meta.url), { type: 'module' })
  const fail = (text) => listeners.forEach((f) => f({ failed: text }))
  worker.onerror = (e) => fail(e.message || 'The twin could not start')
  worker.onmessage = ({ data }) => {
    if (data.id) {
      const w = waiting.get(data.id)
      waiting.delete(data.id)
      data.error ? w.reject(new Error(data.error)) : w.resolve(data.ok)
    } else listeners.forEach((f) => f(data))
  }
}
const ask = (path, body) => new Promise((resolve, reject) => {
  waiting.set(nextId, { resolve, reject })
  worker.postMessage({ id: nextId++, path, body })
})

export async function api(path, body) {
  if (IN_BROWSER) return ask(path, body)
  const r = await fetch('/api/' + path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  return read(r)
}

export async function upload(file) {
  if (file.size > MAX_UPLOAD) throw new Error('File is larger than 20 MB')
  if (IN_BROWSER) return ask('replay', { name: file.name, text: (await file.text()).replace(/^\uFEFF/, '') })
  return read(await fetch('/api/replay?name=' + encodeURIComponent(file.name), { method: 'POST', body: file }))
}

// Calls onEvent with { snap }, { status }, { failed } or { offline }. Returns an unsubscribe function.
export function subscribe(onEvent) {
  if (IN_BROWSER) {
    listeners.add(onEvent)
    return () => listeners.delete(onEvent)
  }
  let sock, timer, stop = false
  const open = () => {
    sock = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`)
    sock.onmessage = (m) => onEvent({ snap: JSON.parse(m.data) })
    sock.onclose = () => { if (!stop) { onEvent({ offline: true }); timer = setTimeout(open, 1500) } }
  }
  open()
  return () => { stop = true; clearTimeout(timer); sock.close() }
}

async function read(r) {
  const data = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed: ' + r.status)
  return data
}

export const LEVEL = {
  good: { icon: '●', label: 'Normal' },
  warning: { icon: '▲', label: 'Warning' },
  serious: { icon: '◆', label: 'Serious' },
  critical: { icon: '■', label: 'Critical' },
}
export const pct = (v) => (v > 0 && v < 0.01 ? '<1%' : Math.round(v * 100) + '%')
export const days = (v) => (v >= 365 ? '365+' : v < 10 ? v.toFixed(1) : Math.round(v).toString())
export const num = (v) => (v == null ? '–' : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2))
