import { LEVEL } from './api.js'

// 2D twin. Every shape reads the live state: colour = component condition, liquid = oil level, fans = fan current.
export default function Transformer({ snap, selected, onSelect }) {
  const level = Object.fromEntries(snap.components.map((c) => [c.id, c]))
  const s = Object.fromEntries(snap.sensors.map((x) => [x.id, x]))
  const read = (id) => (s[id].status === 'ok' && s[id].value != null ? s[id].value : s[id].twin)
  const oil = Math.max(0, Math.min(100, read('oil_level')))
  const fan = Math.max(0, read('fan_current')) / 12.5
  const Part = ({ id, children }) => (
    <g className={`part lv-${level[id].level} ${selected === id ? 'sel' : ''}`} onClick={() => onSelect(id)} role="button" tabIndex={0}
      aria-label={`${id}: ${LEVEL[level[id].level].label}`} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onSelect(id)}>{children}</g>
  )
  const Tag = ({ id, x, y, to, anchor = 'start', name }) => (
    <g className="tag" onClick={() => onSelect(id)}>
      <path d={`M${x} ${y + 4}L${to[0]} ${to[1]}`} />
      <text x={x} y={y} textAnchor={anchor}><tspan className={`dot lv-${level[id].level}`}>{LEVEL[level[id].level].icon}</tspan> {name} {level[id].health.toFixed(0)}%</text>
    </g>
  )
  const coil = (x) => [0, 1, 2, 3, 4, 5, 6].map((i) => <rect key={i} x={x} y={182 + i * 17} width="54" height="12" rx="5" />)
  return (
    <svg viewBox="10 34 640 336" className="twin" aria-label="Transformer cross-section">
      <g className="static">
        <rect x="170" y="140" width="330" height="210" rx="8" className="tank" />
        <rect x="190" y="350" width="36" height="14" /><rect x="444" y="350" width="36" height="14" />
        {[230, 335, 440].map((x) => <g key={x}><path d={`M${x} 140V84`} className="bush" /><path d={`M${x} 78V62`} className="wire" /></g>)}
      </g>
      <Part id="oil">
        <rect x="174" y="144" width="322" height="202" rx="6" className="liquid" />
        <rect x="506" y="86" width="104" height="36" rx="18" className="hollow" />
        <clipPath id="cons"><rect x="506" y="86" width="104" height="36" rx="18" /></clipPath>
        <rect x="506" y={122 - oil * 0.36} width="104" height={oil * 0.36} clipPath="url(#cons)" className="solid" />
        <path d="M520 122V152H496" className="pipe" />
      </Part>
      <Part id="core"><path d="M215 158H455V336H215ZM259 178V316H308V178ZM362 178V316H411V178Z" fillRule="evenodd" className="solid" /></Part>
      <Part id="insulation">{[205, 306, 407].map((x) => <rect key={x} x={x} y="174" width="62" height="130" rx="7" className="wrap" />)}</Part>
      <Part id="winding">{[209, 310, 411].map((x) => <g key={x}>{coil(x)}</g>)}</Part>
      <Part id="cooling">
        {[0, 1, 2, 3, 4].map((i) => <rect key={i} x={86 + i * 15} y="160" width="9" height="170" rx="4" className="solid" />)}
        <path d="M86 164H170M86 326H170" className="pipe" />
        {[205, 285].map((y) => (
          <g key={y} transform={`translate(52 ${y})`}><circle r="25" className="hollow" />
            <g className="blades" style={{ animationDuration: fan > 0.08 ? `${(0.8 / fan).toFixed(1)}s` : '0s' }}>
              {[0, 120, 240].map((a) => <path key={a} transform={`rotate(${a})`} d="M0 0C10 -4 12 -16 4 -21C-4 -18 -4 -8 0 0" />)}</g></g>))}
      </Part>
      <Tag id="cooling" name="Cooling" x={30} y={128} to={[100, 160]} />
      <Tag id="oil" name="Oil" x={520} y={66} to={[556, 90]} />
      <Tag id="winding" name="Winding" x={516} y={206} to={[462, 206]} />
      <Tag id="insulation" name="Insulation" x={516} y={256} to={[468, 256]} />
      <Tag id="core" name="Core" x={516} y={318} to={[450, 326]} />
      <g className="reads">
        <text x="180" y="155">Top oil {read('top_oil').toFixed(0)} °C</text>
        <text x="516" y="223">hot spot {snap.hotspot.toFixed(0)} °C</text>
        <text x="335" y="52" textAnchor="middle">Load {(snap.context.load * 100).toFixed(0)}%, ambient {snap.context.ambient.toFixed(0)} °C{snap.context.rain > 0.1 ? ', rain' : ''}</text>
      </g>
    </svg>
  )
}
