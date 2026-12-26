// Copies the Python twin, trained models and recordings into the static site (used by build:browser).
import { cpSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..')
const out = join(root, 'web', 'dist-browser', 'py')
const skip = new Set(['server.py', 'train.py'])
const files = [
  ...readdirSync(join(root, 'twin')).filter((f) => f.endsWith('.py') && !skip.has(f)).map((f) => 'twin/' + f),
  ...readdirSync(join(root, 'models')).map((f) => 'models/' + f),
  ...readdirSync(join(root, 'data')).filter((f) => f.endsWith('.csv')).map((f) => 'data/' + f),
  'docs/results.json',
]
rmSync(out, { recursive: true, force: true })
for (const f of files) {
  mkdirSync(dirname(join(out, f)), { recursive: true })
  cpSync(join(root, f), join(out, f))
}
writeFileSync(join(out, 'manifest.json'), JSON.stringify(files))
console.log(`bundled ${files.length} Python and data files`)
