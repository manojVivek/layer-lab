import {
  ArrowRight,
  Brain,
  Check,
  Cpu,
  Database,
  HardDrive,
  Layers,
  MemoryStick,
  Network,
  Repeat2,
  X,
} from 'lucide-react'
import type { CSSProperties } from 'react'
import {
  devices,
  distribution,
  indices,
  measure,
  layerDevice,
  pretty,
  route,
  thinking,
  transfer,
  type Frame,
  type Run,
  type Settings,
} from './simulation'
import type { MapProps } from './Map'
import './flow.css'

function LayerRail({
  s,
  frame,
  layer,
  jump,
}: {
  s: Settings
  frame?: Frame
  layer: number
  jump: (n: number) => void
}) {
  const gpu = s.layers - s.cpu
  return (
    <div className="rail">
      <div className="row">
        <h3>
          <Layers />
          Layer {layer} of {s.layers}
        </h3>
        <span>
          {frame ? 'Pass ' + (frame.pass + 1) + ' · ' : ''}
          {layerDevice(s, layer)} · {frame === undefined ? 'Ready' : frame.action}
        </span>
      </div>
      <div className="layer-dots">
        {indices(s.layers).map((i) => (
          <button
            key={i}
            aria-label={'Go to layer ' + (i + 1)}
            aria-current={i + 1 === layer}
            title={'Layer ' + (i + 1) + ' · ' + layerDevice(s, i + 1)}
            className={(i < gpu ? 'gpu-dot' : 'cpu-dot') + (frame && i < layer ? ' passed' : '')}
            onClick={() => jump(i + 1)}
          />
        ))}
      </div>
    </div>
  )
}

function CacheStrip({ s, frame, run }: { s: Settings; frame?: Frame; run: Run }) {
  const written = frame?.written ?? s.prefix
  const used = frame?.committed ?? Math.min(s.prefix, s.window || s.context)
  const start = written - used
  const end = written - s.prefix
  const first = Math.max(0, start - s.prefix, end - 7)
  const visible = run.entries.slice(first, end)
  const previousWritten = frame?.previousWritten ?? written
  const writing = frame && ['prefill', 'write', 'reason'].includes(frame.stage)
  const reading = frame?.stage === 'read' || frame?.stage === 'sweep'
  const visibleHistory = used - visible.length
  const dropped = writing ? Math.min(start, written - previousWritten) : 0
  const removed = run.entries.slice(Math.max(0, start - s.prefix - dropped), Math.max(0, start - s.prefix))
  return (
    <>
      <div className="row">
        <h3>
          <Database />
          {s.mla ? 'Latent cache' : 'KV cache'}
        </h3>
        <small>
          {pretty(used)} / {pretty(s.window || s.context)}
        </small>
      </div>
      <div className={'kv-entries' + (reading ? ' reading' : '')}>
        {visibleHistory > 0 && <b>+{pretty(visibleHistory)}</b>}
        {visible.map((word, i) => (
          <b key={first + i} style={{ '--i': i } as CSSProperties}>
            {word}
          </b>
        ))}
        {!used && indices(Math.min(5, run.prompt.length)).map((i) => <i key={i} />)}
      </div>
      <small>
        {dropped > 0 && removed.length > 0 ? (
          <del>{removed.join(' ')}</del>
        ) : writing ? (
          s.mla ? (
            'Writing compressed state'
          ) : (
            'Writing K + V'
          )
        ) : reading ? (
          s.mla ? (
            'Reading compressed state'
          ) : (
            'Reusing K + V'
          )
        ) : s.window ? (
          'Sliding window'
        ) : (
          'Full context'
        )}
        {start > 0 ? ' · ' + pretty(start) + ' evicted' : ''}
      </small>
    </>
  )
}

function Router({ s, layer, frame, lit }: Pick<MapProps, 's' | 'frame' | 'layer'> & { lit: boolean }) {
  const { selected, misses, pending } = route(s, frame, layer)
  const count = selected.length
  const columns = Math.min(8, count)
  const spacing = Math.min(60, 400 / columns)
  if (!s.experts)
    return (
      <>
        <div className="row">
          <h3>
            <Network />
            Feed-forward
          </h3>
          <small>Dense</small>
        </div>
        <svg viewBox="0 0 400 100" className="branch-graph">
          {indices(16).map((i) => (
            <g key={i}>
              <path d={`M25 50 L200 ${6 + i * 5.8} L375 50`} stroke="#eb9357" fill="none" />
              <circle cx="200" cy={6 + i * 5.8} r="3" fill="#fa722e" />
            </g>
          ))}
        </svg>
        <small>All {pretty(measure(s).m.intermediate)} hidden units</small>
      </>
    )
  return (
    <>
      <div className="row">
        <h3>
          <Network />
          Router
        </h3>
        <small>
          {count} of {s.experts}
        </small>
      </div>
      <svg className="branch-graph" viewBox="0 0 400 118" aria-label="Selected expert connections">
        {selected.map((id, i) => {
          const x = 200 + ((i % 8) - (columns - 1) / 2) * spacing
          const y = count <= 8 ? 86 : i < 8 ? 61 : 100
          const waiting = pending && misses.includes(id)
          const line = `M200 10 C200 39 ${x} 23 ${x} ${y - 14}`
          return (
            <g key={id} className={waiting ? 'waiting' : ''}>
              <path d={line} fill="none" stroke={waiting ? '#8590ae' : '#ea8852'} strokeWidth="2" />
              {lit && <path d={line} fill="none" className="signal" />}
              <rect
                x={x - 22}
                y={y - 15}
                rx="6"
                width="44"
                height="30"
                fill={waiting ? '#ebedf6' : lit ? '#ff884b' : '#ffe2ca'}
                stroke={waiting ? '#8590ae' : '#f98644'}
              />
              <text x={x} y={y + 6} textAnchor="middle">
                {id + 1}
              </text>
            </g>
          )
        })}
        <circle cx="200" cy="11" r="9" fill="#262631" stroke="white" strokeWidth="3" />
      </svg>
      <small>
        {layer > s.layers - s.cpu
          ? 'CPU experts'
          : misses.length
            ? count - misses.length + ' hits · ' + misses.length + ' misses'
            : devices[s.gpu].unified
              ? 'All experts share one pool'
              : 'All selected weights in VRAM'}
      </small>
    </>
  )
}

function Bus({ s, frame, layer }: Pick<MapProps, 's' | 'frame' | 'layer'>) {
  if (devices[s.gpu].unified)
    return (
      <>
        <div className="row">
          <h3>
            <MemoryStick /> Unified memory
          </h3>
          <small>{devices[s.gpu].bandwidth} GB/s</small>
        </div>
        <div className="bus">
          <span>
            <Cpu />
            CPU
          </span>
          <div>
            Shared weights
            <div className="wire" />
          </div>
          <span>
            <Cpu />
            GPU
          </span>
        </div>
        <small>Both processors can read the same weights.</small>
      </>
    )
  const cpu = layer > s.layers - s.cpu
  const { misses, evicted, pending } = route(s, frame, layer)
  const fetching = frame?.stage === 'fetch'
  const moving = !!misses.length && (frame?.stage === 'transfer' || frame?.stage === 'sweep')
  const { volume, ms, bytes } = transfer(s, misses.length)
  const total = transfer(s, frame?.copied ?? 0)
  return (
    <>
      <div className="row">
        <h3>
          <MemoryStick />
          {fetching ? 'SSD read' : 'PCIe'}
        </h3>
        <small>{fetching ? s.disk : s.link} GB/s</small>
      </div>
      <div className="bus">
        <span>
          <HardDrive />
          {fetching ? 'SSD' : 'RAM'}
        </span>
        <div>
          <small>{cpu ? 'CPU layer' : misses.length ? volume : '0 MiB'}</small>
          <div className="wire">{(fetching || moving) && <b key={frame?.pass}>#{misses[0] + 1}</b>}</div>
          <small>
            {cpu
              ? 'Local'
              : misses.length
                ? (fetching ? bytes / (s.disk * 1e6) : ms).toFixed(2) + ' ms est.'
                : s.experts
                  ? 'Cache hit'
                  : 'Local'}
          </small>
        </div>
        <span>
          <Cpu />
          {fetching ? 'RAM' : 'GPU'}
        </span>
      </div>
      <small>
        {cpu
          ? 'Weights from ' + s.backing
          : !s.experts
            ? 'Dense weights in VRAM'
            : moving && pending
              ? 'Replacing ' + evicted.length + ' idle experts'
              : frame
                ? 'PCIe so far · ' + total.ms.toFixed(2) + ' ms est.'
                : 'Estimate per layer'}
      </small>
    </>
  )
}

function Verification({ frame }: { frame: Frame }) {
  return (
    <div className="verify">
      {frame.drafts?.map((word, i) => {
        const dropped = frame.accepted !== undefined && i > frame.accepted
        const mismatch = frame.targets && frame.targets[i] !== word
        const state = dropped ? 'discard' : !frame.targets ? 'proposal' : mismatch ? 'mismatch' : 'match'
        return (
          <div key={i} className={state}>
            <b>{word}</b>
            {frame.targets && (
              <>
                {mismatch || dropped ? <X /> : <Check />}
                <b>{dropped ? 'Skip' : frame.targets[i]}</b>
              </>
            )}
          </div>
        )
      })}
    </div>
  )
}

function Result({ s, frame, run, lesson }: { s: Settings; frame?: Frame; run: Run; lesson: number }) {
  if (frame && frame === run.frames.at(-1)) {
    const cost = transfer(
      s,
      run.frames.reduce((sum, f) => sum + (['reason', 'write'].includes(f.stage) ? f.copied : 0), 0),
    )
    return (
      <>
        <div className="row">
          <h3>
            <Check />
            Generated {frame.offset} tokens
          </h3>
          <small>{frame.pass + 1} passes</small>
        </div>
        <div className="answer">
          {run.words.map((word, i) => (
            <b key={i}>{word}</b>
          ))}
        </div>
        <small>
          {devices[s.gpu].unified
            ? 'Weights in shared memory'
            : cost.volume + ' via PCIe · ' + cost.ms.toFixed(2) + ' ms estimated transfer'}
        </small>
      </>
    )
  }
  const budget = thinking(s)
  const progress = frame?.token ?? 0
  const reasoning = budget > 0 && (progress < budget || frame?.stage === 'reason')
  if (reasoning)
    return (
      <>
        <div className="row">
          <h3>
            <Brain />
            Reasoning
          </h3>
          <small>
            {Math.min(progress, budget)} / {budget} extra tokens
          </small>
        </div>
        <div className="thought-path">
          <Repeat2 />
          {indices(budget).map((i) => (
            <b className={i < progress ? 'done' : ''} key={i}>
              R{i + 1}
            </b>
          ))}
          <ArrowRight />
          Answer
        </div>
      </>
    )
  if (frame?.drafts)
    return (
      <>
        <div className="row">
          <h3>
            <Network />
            Multi-token prediction
          </h3>
          <small>{frame.action}</small>
        </div>
        <Verification frame={frame} />
      </>
    )
  const offset = Math.min(s.limit - 1, frame?.offset ?? 0)
  const choices = distribution(s, lesson, offset)
    .filter((c) => c.probability > 0)
    .slice(0, 3)
  const sampled = frame?.stage === 'sample' ? run.words[offset] : undefined
  return (
    <>
      <div className="row">
        <h3>Next token</h3>
        <small>
          {sampled
            ? 'Sampled “' + sampled + '”'
            : s.mtp
              ? 'MTP · up to ' + s.draft + ' drafts'
              : 'Sample probabilities'}
        </small>
      </div>
      <div className="choices">
        {choices.map((c) => (
          <span key={c.word} className={sampled === c.word ? 'picked' : ''}>
            <b>{c.word}</b>
            <i style={{ width: c.probability * 100 + '%' }} />
            {Math.round(c.probability * 100)}%
          </span>
        ))}
      </div>
    </>
  )
}

export function Flow({
  map,
  lesson,
  run,
  jump,
}: {
  map: MapProps
  lesson: number
  run: Run
  jump: (n: number) => void
}) {
  const { s, frame, select, layer } = map
  const stage = frame?.stage
  const routing = frame?.part === 'experts' || stage === 'transfer' || stage === 'fetch' || stage === 'sweep'
  const reading = stage === 'read' || stage === 'project' || stage === 'sweep'
  const writing = stage === 'prefill' || stage === 'write' || stage === 'reason'
  const source = frame?.input ?? run.prompt.at(-1)
  const returning = frame && frame !== run.frames.at(-1) && (stage === 'reason' || stage === 'write')
  const node = (active: boolean) => 'flow-node' + (active ? ' active' : '')
  const thinkingNow = (frame?.token ?? 0) < thinking(s) || stage === 'reason'
  return (
    <div className="flow-wrap">
      <div className="flow">
        <LayerRail s={s} frame={frame} layer={layer} jump={jump} />
        <div className="circuit">
          {returning && (
            <div className="feedback">
              <span>{run.entries[frame.written - s.prefix - 1]}</span>
            </div>
          )}
          <div className="flow-line">
            <button
              className={node(reading || stage === 'embed' || stage === 'lookup')}
              onClick={() => select(stage === 'embed' || stage === 'lookup' ? 'embedding' : 'attention')}
            >
              <div className="row">
                <h3>
                  <Cpu />
                  Attention
                </h3>
                <small>{measure(s).m.heads} heads</small>
              </div>
              <div className="query">
                <b>{source}</b>
                <ArrowRight />
                <div>
                  {indices(measure(s).m.heads).map((i) => (
                    <i key={i} style={{ '--i': i } as CSSProperties} />
                  ))}
                </div>
              </div>
              <small>
                {frame?.pass
                  ? 'Decode pass ' + (frame.pass + 1)
                  : 'Prompt · ' + run.prompt.length + ' tokens'}
              </small>
            </button>
            <div className={'edge across' + (reading ? ' back' : writing ? ' forward' : '')} />
            <button className={node(writing || reading)} onClick={() => select('cache')}>
              <CacheStrip s={s} frame={frame} run={run} />
            </button>
          </div>
          <div className={'edge down' + (routing ? ' forward' : '')} />
          <div className="flow-line">
            <button className={node(routing)} onClick={() => select('experts')}>
              <Router {...map} lit={routing} />
            </button>
            <div className={'edge across' + (stage === 'transfer' ? ' back' : '')} />
            <button
              className={node(
                stage === 'fetch' ||
                  stage === 'transfer' ||
                  (stage === 'sweep' && !!frame?.routes[layer - 1].misses.length),
              )}
              onClick={() => select('bus')}
            >
              <Bus {...map} />
            </button>
          </div>
          <div
            className={
              'edge down' +
              (stage === 'sample' || stage === 'logits' || stage === 'reason' || frame?.drafts
                ? ' forward'
                : '')
            }
          />
          <button
            className={
              node(!!frame?.drafts || stage === 'sample' || stage === 'logits' || stage === 'reason') +
              ' result'
            }
            onClick={() => select(thinkingNow ? 'reasoning' : frame?.drafts ? 'mtp' : 'output')}
          >
            <Result s={s} frame={frame} run={run} lesson={lesson} />
          </button>
        </div>
      </div>
    </div>
  )
}
