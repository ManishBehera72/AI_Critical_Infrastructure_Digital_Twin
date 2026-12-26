export async function api(path, body) {
  const r = await fetch('/api/' + path, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  return read(r)
}

export async function upload(file) {
  return read(await fetch('/api/replay?name=' + encodeURIComponent(file.name), { method: 'POST', body: file }))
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
