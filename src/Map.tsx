import { useLevel } from './Detail'
import { Weights } from './Weights'
import { useState, useId, type ReactNode } from 'react'
import {
  indices,
  bitsLabel,
  cacheElements,
  expertBits,
  models,
  type Settings,
  type Part,
  type Frame,
  route,
  measure,
  size,
} from './simulation'

type Palette = [string, string, string]
const blue: Palette = ['#b7d6ff', '#91b8ee', '#6c94d3']
const violet: Palette = ['#d2c9ff', '#a99cf3', '#9383df']
const lilac: Palette = ['#ded8ff', '#bfb4fa', '#a295e4']
const peach: Palette = ['#ffe0be', '#ffbd89', '#ed9768']
const orange: Palette = ['#ff903e', '#ff6720', '#e04f10']
const mint: Palette = ['#aeefd9', '#7edbbe', '#4fb59e']
const empty: Palette = ['#f5f6fa', '#e4e6ee', '#cfd3dd']
const ink = '#32323e'
const slope = 0.28
const center = 350
const radius = 185
const d = radius / 2
const extent = radius * slope

function Tile({
  x = 0,
  y = 0,
  w = d,
  h = d,
  depth = 14,
  colors,
  lines = 0,
  cross = 0,
  stroke = 1,
}: {
  x?: number
  y?: number
  w?: number
  h?: number
  depth?: number
  colors: Palette
  lines?: number
  cross?: number
  stroke?: number
}) {
  const leftX = -w - h,
    rightX = w + h,
    leftY = (w - h) * slope,
    edge = (w + h) * slope,
    frontX = h - w
  const top = [-frontX + ',' + -edge, rightX + ',' + -leftY, frontX + ',' + edge, leftX + ',' + leftY].join(
    ' ',
  )
  return (
    <g transform={`translate(${x} ${y})`} stroke={ink} strokeWidth={stroke} strokeLinejoin="round">
      <path d={`M${leftX} ${leftY} l0 ${depth} ${2 * h} ${2 * h * slope} v${-depth}Z`} fill={colors[1]} />
      <path d={`M${rightX} ${-leftY} l0 ${depth} ${-2 * w} ${2 * w * slope} v${-depth}Z`} fill={colors[2]} />
      <polygon points={top} fill={colors[0]} />
      {(lines > 0 || cross > 0) && (
        <g fill="none" strokeWidth=".85" opacity=".54">
          {indices(lines - 1).map((i) => {
            const t = ((i + 1) * 2 * w) / lines
            return (
              <path key={i} d={`M${leftX + t} ${leftY - t * slope} l${2 * h} ${2 * h * slope} v${depth}`} />
            )
          })}
          {indices(cross - 1).map((i) => {
            const t = ((i + 1) * 2 * h) / cross
            return (
              <path
                key={i}
                d={`M${leftX + t} ${leftY + t * slope + depth} v${-depth} l${2 * w} ${-2 * w * slope}`}
              />
            )
          })}
        </g>
      )}
    </g>
  )
}

function Callout({
  x,
  y,
  label,
  sub,
  tx,
  ty,
  right = false,
  selected = false,
}: {
  x: number
  y: number
  label: string
  sub: string
  tx: number
  ty: number
  right?: boolean
  selected?: boolean
}) {
  const a = right ? x - 10 : x
  const b = right ? Math.min(tx + 23, x - 10) : Math.min(157, tx - 23)
  return (
    <g className="callout">
      <path d={`M${a} ${y} H${b} L${tx} ${ty}`} stroke={ink} fill="none" strokeWidth="1.1" />
      <circle cx={tx} cy={ty} r="3.7" fill={ink} stroke="#fff" strokeWidth="1.2" />
      <text x={x} y={y - 9} fontWeight="600" fontSize="17" fill={selected ? '#d34b08' : '#24242b'}>
        {label}
      </text>
      <text x={x} y={y + 19} className="map-sub">
        {sub}
      </text>
    </g>
  )
}

export interface MapProps {
  s: Settings
  frame?: Frame
  part: Part
  select: (p: Part) => void
  layer: number
  hoverExpert?: number
  onHoverExpert?: (id?: number) => void
}

export function ModelMap({ s, frame, part, select, layer, hoverExpert, onHoverExpert }: MapProps) {
  const level = useLevel()
  const { m, gpuLayers } = measure(s)
  const { selected, resident, misses, pending } = route(s, frame, layer)
  const running = frame !== undefined
  const uid = useId()
  const packet: Partial<Record<Part, [number, number]>> = {
    embedding: [center, 66],
    attention: [center, 191],
    experts: [center, 334],
    bus: [center, 334],
    stack: [center, 458],
    cache: [633, 240],
    output: [center, 604],
    mtp: [624, 613],
    reasoning: [720, 404],
  }

  const depth = 6 + expertBits(s) * 0.85
  const rows = s.experts === 256 ? 16 : 8
  const columns = s.experts / rows
  function expertPosition(id: number) {
    const row = Math.floor(id / columns)
    const col = id % columns
    const u = radius * ((col + 0.5) / columns - 0.5)
    const v = radius * ((row + 0.5) / rows - 0.5)
    const raised = selected.includes(id) ? 9 : 0
    return { x: u - v, y: (u + v) * slope - raised, raised }
  }
  const highlighted =
    hoverExpert !== undefined && hoverExpert < s.experts ? expertPosition(hoverExpert) : null
  const widthScale = Math.sqrt(s.width / m.width)
  const density = Math.round([4, 16, 22, 28][level] * widthScale)
  const stackCount = Math.min(8, Math.ceil((s.layers - 1) / 8))
  const spacing = 7 + expertBits(s) * 0.32
  const stackTop = 490 - spacing * (stackCount - 1)
  const point =
    frame?.stage === 'sweep'
      ? [center, stackTop + spacing * (stackCount - 1) * ((layer - 1) / (s.layers - 1))]
      : frame && packet[frame.part]
  const cacheLevels = s.window ? 1 : 2 + Math.log2(s.context / 1024)
  const cacheDepth = 4 + s.kvBits * 0.6
  const cacheW = Math.min(36, 22 + (cacheElements(s) / 256) * 0.85 + s.batch * 0.75)
  const cacheTop = 247 - (cacheLevels - 1) * (cacheDepth + 5)
  const cacheX = 633
  const connectY = Math.max(170, Math.min(220, cacheTop + 16))
  const outputY = 604
  function component(id: Part, label: string, children: ReactNode) {
    return (
      <g
        role="button"
        tabIndex={0}
        aria-label={label}
        className={`component ${id} ${frame?.part === id ? 'flowing' : ''}`}
        onClick={() => select(id)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            select(id)
          }
        }}
      >
        {children}
      </g>
    )
  }
  return (
    <svg className="model-map" viewBox="0 0 760 675" aria-label="Logical model map" role="group">
      <defs>
        <filter id={uid + 'blur'} x="-50%" y="-70%" width="200%" height="260%">
          <feGaussianBlur stdDeviation="8" />
        </filter>
      </defs>
      <g className="guides" stroke="#7f8391" strokeDasharray="4 5" strokeWidth="1.1">
        {[-radius, 0, radius].map((dx) => (
          <path key={dx} d={`M${center + dx} ${82 + (dx ? 0 : extent)} v523`} />
        ))}
      </g>
      <path
        className="ground"
        fill="#36344c"
        opacity=".16"
        filter={`url(#${uid}blur)`}
        d={`M165 ${outputY + 26}l185 -58 185 58 -185 58Z`}
      />
      {component(
        'output',
        'Output head',
        <>
          <Tile x={center} y={outputY} depth={depth + 4} colors={blue} lines={density} cross={8} />
          <Callout
            x={20}
            y={outputY + 38}
            label={level ? 'Output head' : 'Next piece'}
            sub={
              level === 0
                ? 'Make a guess'
                : level === 3
                  ? 'W · ' + m.vocab + ' × ' + s.width
                  : 'Logits → token'
            }
            tx={222}
            ty={outputY + 25}
            selected={part === 'output'}
          />
        </>,
      )}
      {s.mtp &&
        component(
          'mtp',
          'MTP draft head',
          <>
            <path d="M535 608 H565" stroke="#e96528" strokeWidth="2" strokeDasharray="4 3" />
            <Tile x={624} y={613} w={36} h={28} colors={orange} depth={9} lines={s.draft + 1} />
            <Callout
              right
              x={632}
              y={567}
              tx={624}
              ty={611}
              label="MTP"
              sub={s.draft + ' drafts'}
              selected={part === 'mtp'}
            />
          </>,
        )}
      {component(
        'stack',
        'Transformer layers',
        <>
          {indices(stackCount).map((i) => (
            <Tile
              x={center}
              y={490 - i * spacing}
              key={i}
              colors={i * 8 < s.cpu ? empty : i === stackCount - 1 ? lilac : violet}
              depth={spacing - 2.4}
              lines={i === stackCount - 1 ? 8 : 0}
              cross={i === stackCount - 1 ? 8 : 0}
            />
          ))}
          <path stroke={ink} strokeWidth="1.2" fill="none" d={`M541 ${stackTop} h7 V${490 + spacing} h-7`} />
          <Callout
            right
            x={582}
            y={449}
            tx={548}
            ty={stackTop + (spacing * stackCount) / 2}
            label={frame?.stage === 'sweep' ? 'Layer ' + layer : 'Other layers'}
            sub={s.cpu ? s.cpu + ' on CPU' : s.layers - 1 + ' × blocks'}
            selected={part === 'stack'}
          />
        </>,
      )}
      {component(
        'experts',
        s.experts ? 'MoE experts' : 'Feed-forward network',
        <>
          {s.experts ? (
            <g transform={`translate(${center} 334)`}>
              <Tile colors={peach} depth={4} y={depth + 6} />
              {indices(s.experts).map((id) => {
                const { x, y, raised } = expertPosition(id)
                const hot = selected.includes(id)
                const onGPU = layer <= gpuLayers && resident.includes(id)
                return (
                  <g
                    key={id}
                    onPointerEnter={() => onHoverExpert?.(id)}
                    onPointerLeave={() => onHoverExpert?.(undefined)}
                    data-highlight={hoverExpert === id}
                  >
                    <Tile
                      x={x}
                      y={y}
                      w={radius / rows / 2 - 1.15}
                      h={radius / columns / 2 - 1.15}
                      depth={depth + 5 + raised}
                      stroke={0.87}
                      colors={hot ? (pending && misses.includes(id) ? blue : orange) : onGPU ? peach : empty}
                    />
                  </g>
                )
              })}
              {(frame?.part === 'experts' || frame?.part === 'bus') && (
                <g pointerEvents="none">
                  {selected.map((id) => {
                    const { x, y } = expertPosition(id)
                    const path = `M0 -63 C0 -35 ${x} -65 ${x} ${y}`
                    return (
                      <g key={id}>
                        <path d={path} fill="none" stroke="#843e20" strokeWidth="2" />
                        <path d={path} fill="none" className="signal" />
                        <circle cx={x} cy={y} r="4" fill="#fff" stroke="#d65213" />
                      </g>
                    )
                  })}
                  <circle cy="-63" r="8" fill="#272834" stroke="white" strokeWidth="2" />
                </g>
              )}
              {highlighted && (
                <circle
                  cx={highlighted.x}
                  cy={highlighted.y}
                  r="6.5"
                  fill="#252631"
                  stroke="white"
                  strokeWidth="2.5"
                  pointerEvents="none"
                />
              )}
            </g>
          ) : (
            <Tile x={center} y={334} depth={depth + 10} colors={peach} lines={density} cross={4} />
          )}
          <Callout
            x={20}
            y={353}
            tx={206}
            ty={344}
            label={level === 0 ? 'Refine' : s.experts ? 'MoE experts' : 'Feed-forward'}
            sub={s.experts ? s.active + ' of ' + s.experts + ' active' : 'Dense network'}
            selected={part === 'experts'}
          />
          {!!s.experts && s.cache < s.experts && layer <= gpuLayers && (
            <text x="28" y="397" className="map-sub">
              {misses.length} {pending ? 'misses' : 'fetched'}
            </text>
          )}
        </>,
      )}
      <g
        data-bridge="cache"
        fill="none"
        stroke="#3d967e"
        strokeWidth="1.65"
        strokeDasharray="5 4"
        className={frame?.part === 'cache' || frame?.part === 'attention' ? 'transferring' : ''}
      >
        {[0, 1, 2].map((i) => (
          <path key={i} d={`M489 ${190 + 8 * i} H552 L591 ${connectY + 8 * i} H615`} />
        ))}
      </g>
      {component(
        'attention',
        'Attention heads',
        <>
          <Tile x={center} y={206 + depth} colors={violet} depth={5} />
          {indices(8).map((i) => {
            const offset = ((i - 3.5) * radius) / 8
            return (
              <Tile
                key={i}
                x={center + offset}
                y={191 + offset * slope}
                w={d}
                h={radius / 16 - 1.45}
                depth={depth + 14}
                colors={
                  m.hybrid
                    ? i % 4 === 3
                      ? mint
                      : lilac
                    : !s.mla && Math.floor((i * Math.min(8, s.groups)) / 8) % 2
                      ? lilac
                      : violet
                }
                lines={m.heads / 8}
              />
            )
          })}
          <Callout
            x={20}
            y={219}
            tx={208}
            ty={208}
            label={level === 0 ? 'Look back' : m.hybrid ? 'Hybrid attention' : s.mla ? 'MLA' : 'Attention'}
            sub={
              level === 0
                ? 'Find clues'
                : m.hybrid
                  ? s.mla
                    ? '3 linear · 1 MLA'
                    : '3 linear · 1 sparse'
                  : m.heads + (s.mla ? ' heads' : ' Q · ' + s.groups + ' KV')
            }
            selected={part === 'attention'}
          />
        </>,
      )}
      {component(
        'embedding',
        'Token embedding',
        <>
          <Tile x={center} y={66} colors={blue} depth={depth + 5} lines={density} cross={8} />
          <Callout
            x={20}
            y={76}
            tx={212}
            ty={87}
            label={level ? 'Embedding' : 'Lookup'}
            sub={
              level === 0
                ? 'Piece → numbers'
                : level >= 2
                  ? m.vocab + ' × ' + s.width
                  : s.width.toLocaleString('en-US') + ' dim'
            }
            selected={part === 'embedding'}
          />
        </>,
      )}
      {component(
        'cache',
        'KV cache',
        <>
          <ellipse
            cx={cacheX}
            cy="278"
            rx="52"
            ry="13"
            fill="#294c48"
            opacity=".16"
            filter={`url(#${uid}blur)`}
          />
          {indices(cacheLevels).map((i) => (
            <Tile
              key={i}
              x={cacheX}
              y={247 - i * (cacheDepth + 5)}
              w={cacheW}
              h={cacheW}
              colors={s.mla && i === cacheLevels - 1 ? blue : mint}
              depth={cacheDepth}
              lines={4}
              cross={4}
            />
          ))}
          <g className="callout">
            {running && (
              <g transform="translate(567 286)">
                {indices(Math.min(16, frame.committed)).map((i) => (
                  <rect key={i} x={i * 8.5} y="0" rx="1" width="6.5" height="11" fill="#52b59c" />
                ))}
              </g>
            )}
            <path d={`M${cacheX} ${cacheTop - 5} v-41`} stroke={ink} strokeWidth="1.1" />
            <circle cx={cacheX} cy={cacheTop - 5} r="3.7" stroke="white" fill={ink} />
            <text
              x={cacheX}
              y={cacheTop - 73}
              fontSize="17"
              textAnchor="middle"
              fontWeight="600"
              fill={part === 'cache' ? '#d34b08' : '#24242b'}
            >
              {s.mla ? 'Latent cache' : 'KV cache'}
            </text>
            <text x={cacheX} y={cacheTop - 52} textAnchor="middle" className="map-sub">
              {running
                ? frame.committed.toLocaleString('en-US') + ' tokens'
                : (s.window ? s.window + ' slots' : s.context / 1024 + 'K') + ' · ' + bitsLabel(s.kvBits)}
            </text>
          </g>
        </>,
      )}
      {s.effort !== 'Off' &&
        component(
          'reasoning',
          'Reasoning loop',
          <g>
            <path
              d="M475 599 L524 540 H726 Q744 540 744 524 V324 Q744 308 726 308 H558 L568 303 M558 308 L568 313"
              stroke="#db6429"
              strokeWidth="2"
              fill="none"
              strokeDasharray="6 3"
              className={frame?.part === 'reasoning' ? 'transferring' : ''}
            />
            <text x="708" y="335" textAnchor="end" fontSize="14" fontWeight="600">
              Reasoning · {s.effort}
            </text>
          </g>,
        )}
      {point && (
        <g
          className={`packet ${frame?.part}`}
          style={{ transform: `translate(${point[0]}px,${point[1]}px)` }}
          pointerEvents="none"
        >
          <circle r="13" fill="white" stroke="#202126" strokeWidth="1.5" />
          <circle r="7.5" fill="#ff6720" />
        </g>
      )}
    </svg>
  )
}

export function MemoryMap(props: MapProps & { compact?: boolean }) {
  const [allocation, setAllocation] = useState(!models[props.s.model].hybrid)
  const tabs = !props.compact && (
    <div className="tabs memory-tabs">
      <button aria-pressed={!allocation} onClick={() => setAllocation(false)}>
        Weights
      </button>
      <button aria-pressed={allocation} onClick={() => setAllocation(true)}>
        Allocation
      </button>
    </div>
  )
  if (!props.compact && !allocation)
    return (
      <div className="memory-map">
        {tabs}
        <Weights s={props.s} />
      </div>
    )
  return <Allocation {...props} tabs={tabs} />
}

function Allocation({ s, part, select, frame, tabs }: MapProps & { tabs: ReactNode }) {
  const {
    used,
    parts,
    totalMemory,
    unified,
    exceeds,
    largest,
    host,
    ngram,
    gpu,
    kv,
    kvPerToken,
    capacity: slotsReserved,
  } = measure(s)
  const capacity = Math.max(used, totalMemory)
  const level = useLevel()
  const count = [60, 320, 512, 1024][level]
  // Assign fractional tiles by cumulative allocation to keep all regions contiguous.
  let allocated = 0
  const slots = parts.flatMap((p) => {
    const start = Math.round((count * allocated) / capacity)
    allocated += p.value
    return indices(Math.round((count * allocated) / capacity) - start).map(() => p)
  })
  return (
    <div className={'memory-map ' + (level === 0 ? 'simple-memory' : level >= 2 ? 'detail-memory' : '')}>
      {tabs}
      <div className="row">
        <h2>{unified ? 'Unified memory' : 'GPU allocation'}</h2>
        <small>
          {size(used)} / {totalMemory} GiB
        </small>
      </div>
      {exceeds && s.cards > 1 && (
        <div className="warning">GPU {largest.id + 1} exceeds its individual capacity.</div>
      )}
      <div className="pages">
        {indices(count).map((i) => {
          const p = slots[i]
          return <div key={i} style={{ background: p?.color, opacity: p && part === p.id ? 1 : 0.74 }} />
        })}
      </div>
      <div className="row">
        <small>≈ {size(capacity / count)} per tile</small>
        <small>
          {size(Math.abs(totalMemory - used))} {used > totalMemory ? 'over capacity' : 'free'}
        </small>
      </div>
      {level === 3 &&
        measure(s).shards.map((card) => (
          <div className="shard-meter" key={card.id}>
            GPU {card.id + 1} · {size(card.weights)} weights + {size(card.cache)} cache
            <div className="fill">
              {[card.weights, card.cache].map((v, i) => (
                <span key={i} style={{ background: parts[i].color, width: (100 * v) / card.peak + '%' }} />
              ))}
            </div>
          </div>
        ))}
      <div className="allocations">
        {parts.map((p) => (
          <button className={part === p.id ? 'chosen' : ''} onClick={() => select(p.id)} key={p.id}>
            <i style={{ background: p.color }} />
            {p.name}
            <b>{size(p.value)}</b>
          </button>
        ))}
      </div>
      <p>
        KV cache in use ·{' '}
        {size(((frame?.committed ?? Math.min(s.prefix, slotsReserved)) * kvPerToken * s.batch) / 2 ** 30)} of{' '}
        {size(kv)} reserved
      </p>
      <div className="fill">
        <span
          style={{
            width: ((frame?.committed ?? Math.min(s.prefix, slotsReserved)) * 100) / slotsReserved + '%',
          }}
        />
      </div>
      {!!ngram && (
        <p>
          {size(gpu.state)} fixed state · {size(gpu.index)} sparse index · {size(ngram)} n-gram table{' '}
          {s.tableOnDisk ? 'on SSD' : unified ? 'in shared memory' : 'in RAM'}
        </p>
      )}
      {!unified && (
        <p>
          {s.backing} · {size(host)} of weights offloaded
        </p>
      )}
    </div>
  )
}
