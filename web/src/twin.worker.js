// Runs the Python twin in the browser. Used by the static (Vercel) build only.
// Relative addresses count from this worker's folder (assets/), so the site also works below a sub-path.
const PYODIDE = new URL(import.meta.env.VITE_PYODIDE_URL || 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/', self.location.href).href
const FILES = new URL('../py/', self.location.href).href
const TICK_MS = 50, SEND_MS = 250
let twin

const status = (text) => postMessage({ status: text })

async function boot() {
  status('Downloading Python (about 16 MB, first visit only)…')
  const { loadPyodide } = await import(/* @vite-ignore */ PYODIDE + 'pyodide.mjs')
  const py = await loadPyodide({ indexURL: PYODIDE })
  await py.loadPackage('numpy', { messageCallback: () => {} })
  status('Loading the twin and its models…')
  const get = async (f) => {
    const r = await fetch(FILES + f)
    if (!r.ok) throw new Error('Missing file ' + f)
    return r
  }
  const files = await (await get('manifest.json')).json()
  await Promise.all(files.map(async (f) => {
    const data = new Uint8Array(await (await get(f)).arrayBuffer())
    py.FS.mkdirTree('/app/' + f.slice(0, f.lastIndexOf('/')))
    py.FS.writeFile('/app/' + f, data)
  }))
  status('Learning the healthy baseline…')
  py.runPython('import sys; sys.path.insert(0, "/app")')
  twin = py.pyimport('twin.browser')
  twin.start()
}

let owed = 0, last = 0, sent = 0, speed = 48, running = false
function loop() {
  const now = performance.now()
  if (running) {
    owed = Math.min(owed + ((now - last) / 1000) * speed, speed * 0.5 + 1)
    const n = Math.floor(owed)
    if (n) owed -= twin.advance(n)
  }
  last = now
  if (performance.now() - sent >= SEND_MS) send()
  setTimeout(loop, TICK_MS)
}

function send() {
  sent = performance.now()
  const text = twin.snapshot()
  const snap = JSON.parse(text)
  speed = snap.speed
  running = snap.running
  postMessage({ snap })
}

const ready = boot()
ready.then(() => { last = performance.now(); loop() }, (e) => postMessage({ failed: String(e.message || e) }))

onmessage = async ({ data }) => {
  try {
    await ready
    const r = JSON.parse(twin.call(data.path, data.body === undefined ? '' : JSON.stringify(data.body)))
    postMessage({ id: data.id, ...r })
    send()
  } catch (e) {
    postMessage({ id: data.id, error: String(e.message || e) })
  }
}
