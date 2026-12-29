import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-basic-dist-min'

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim()
export const color = (n) => css('--' + n)
export const wash = (n, a = 0.14) => {
  const h = css('--' + n).replace('#', '')
  return `rgba(${[0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)).join(',')},${a})`
}

export function useTheme() {
  const q = window.matchMedia('(prefers-color-scheme: dark)')
  const [dark, set] = useState(q.matches)
  useEffect(() => {
    const f = (e) => set(e.matches)
    q.addEventListener('change', f)
    return () => q.removeEventListener('change', f)
  }, [])
  return dark
}

export const line = (x, y, name, c, extra = {}) => ({
  x, y, name, mode: 'lines', type: 'scatter', line: { color: color(c), width: 2, ...extra.line },
  hovertemplate: '%{y:.4~g}', ...Object.fromEntries(Object.entries(extra).filter(([k]) => k !== 'line')),
})

// 80 % range as a wash behind its median line
export const band = (x, lo, hi, c) => [
  { x, y: lo, mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, type: 'scatter' },
  { x, y: hi, mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: wash(c), hoverinfo: 'skip', showlegend: false, type: 'scatter' },
]

export function Chart({ title, note, traces, height = 210, y = {}, x = {}, limit, legend = true }) {
  const ref = useRef()
  const dark = useTheme()
  useEffect(() => {
    const ink = color('ink-2'), grid = color('grid')
    const axis = { gridcolor: grid, linecolor: color('axis'), zeroline: false, tickfont: { color: ink, size: 11 }, title: { font: { color: ink, size: 11 } } }
    const shown = traces.filter((t) => t.showlegend !== false).length
    const layout = {
      height, margin: { l: 46, r: 14, t: legend && shown > 1 ? 26 : 8, b: 34 },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: ink, size: 11 },
      xaxis: { ...axis, showgrid: false, ...x, title: { ...axis.title, text: x.title ?? 'Day', standoff: 4 } },
      yaxis: { ...axis, ...y, title: { ...axis.title, text: y.title ?? '', standoff: 6 } },
      showlegend: legend && shown > 1, legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { color: ink } },
      hovermode: 'x unified', hoverlabel: { bgcolor: color('surface'), bordercolor: grid, font: { color: color('ink') } },
      uirevision: title,
      shapes: limit ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: limit.y, y1: limit.y, layer: 'below', line: { color: ink, width: 1.5, dash: '6px,4px' } }] : [],
      annotations: limit ? [{ xref: 'paper', x: 1, xanchor: 'right', y: limit.y, yanchor: 'bottom', text: `${limit.name} ${limit.y}`, showarrow: false, font: { color: ink, size: 11 } }] : [],
    }
    Plotly.react(ref.current, traces, layout, { displayModeBar: false, responsive: true })
  }, [traces, height, dark])
  useEffect(() => { const el = ref.current; return () => Plotly.purge(el) }, [])
  return <figure className="chart"><figcaption><b>{title}</b>{note && <span>{note}</span>}</figcaption><div ref={ref} style={{ height }} /></figure>
}
