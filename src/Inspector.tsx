import { useLevel } from './Detail'
import { useState } from 'react'
import {
  ChevronDown,
  ChevronRight,
  ChevronLeft,
  CircuitBoard,
  ScanSearch,
  ArrowUpRight,
  TriangleAlert,
} from 'lucide-react'
import { Dialog, type ControlsProps } from './Controls'
import {
  names,
  measure,
  pretty,
  size,
  billions,
  devices,
  route,
  transfer,
  indices,
  formatName,
  expertBits,
  cacheElements,
  thinking,
  type Part,
} from './simulation'
import { Probabilities, Drafts } from './TokenCharts'
import type { MapProps } from './Map'

export function GpuStats({ s, update, select }: ControlsProps & Pick<MapProps, 'select'>) {
  const { device, used, parts, host, ngram, unified, totalMemory, largest, exceeds: over } = measure(s)
  return (
    <section className="gpu">
      <h2>
        <CircuitBoard /> {unified ? 'Unified memory' : 'GPU memory'} {s.cards > 1 ? `× ${s.cards}` : ''}
      </h2>
      <div className="select-wrap">
        <select value={s.gpu} aria-label="GPU" onChange={(e) => update({ gpu: +e.target.value }, 'memory')}>
          {devices.map((d, i) => (
            <option key={d.name} value={i}>
              {d.unified ? 'Apple' : 'NVIDIA'} {d.name} · {d.memory} GiB
            </option>
          ))}
        </select>
        <ChevronDown size={16} />
      </div>
      <div className={'row usage' + (over ? ' over' : '')}>
        <div>
          <strong>{used.toFixed(2)}</strong> / {totalMemory} GiB
        </div>
        <b>{Math.round((used * 100) / totalMemory)}%</b>
      </div>
      <div className="meter">
        {parts.map((p) => (
          <button
            key={p.id}
            title={p.name + ' · ' + size(p.value)}
            onClick={() => select(p.id)}
            style={{ background: p.color, width: (p.value / Math.max(used, totalMemory)) * 100 + '%' }}
          />
        ))}
      </div>
      <div className="legend">
        {parts.map((p) => (
          <button key={p.id} onClick={() => select(p.id)}>
            <i style={{ background: p.color }} />
            {p.name}
            <b>{size(p.value)}</b>
          </button>
        ))}
      </div>
      {!!ngram && (
        <small>
          N-gram table · {size(ngram)} {s.tableOnDisk ? 'on SSD' : unified ? 'included above' : 'in RAM'}
        </small>
      )}
      {host > 0.0001 && (
        <small>
          {size(host)} offloaded to {s.backing}
        </small>
      )}
      {over && (
        <div className="warning">
          <TriangleAlert size={17} /> {unified ? 'Shared memory' : 'GPU ' + (largest.id + 1)} needs{' '}
          {size(largest.peak - device.memory)} more.{' '}
          {unified ? 'Try a smaller variant.' : 'Try offloading or a larger GPU.'}
        </div>
      )}
    </section>
  )
}

interface InspectorProps extends MapProps {
  pause: () => void
  lesson: number
  setLayer: (n: number) => void
}
export function Inspector({
  s,
  part,
  frame,
  layer,
  setLayer,
  pause,
  lesson,
  hoverExpert,
  onHoverExpert,
}: InspectorProps) {
  const level = useLevel()
  const [detail, setDetail] = useState(false)
  const {
    capacity,
    m,
    active,
    total,
    weights,
    kv,
    kvPerToken,
    host,
    activation,
    readMs,
    gpuLayers,
    ffn,
    gpu,
    file,
    unified,
    tableRAM,
    draftWeights,
    ngram,
  } = measure(s)
  const { selected, resident, misses, pending, evicted } = route(s, frame, layer)
  const moe = s.experts > 0
  const linear = m.hybrid && layer % 4 !== 0
  const tokenLayer = s.mla ? 'MLA' : 'Sparse'
  const title =
    part === 'bus' && unified
      ? 'Unified memory'
      : part === 'experts' && !moe
        ? 'Feed-forward network'
        : names[part]
  const filled = frame?.committed ?? Math.min(capacity, s.prefix)
  const offset = frame?.offset ?? 0
  const cost = transfer(s, misses.length)
  const info: Record<Part, [string, string, string]> = {
    experts: moe
      ? [
          pending && misses.length
            ? 'Blue experts need a transfer through RAM. Loading ' +
              cost.volume +
              ' at ' +
              s.link +
              ' GB/s adds about ' +
              cost.ms.toFixed(2) +
              ' ms in this layer.'
            : 'The router selects ' +
              s.active +
              ' of ' +
              s.experts +
              ' experts for each token.' +
              (m.hybrid
                ? ' One shared expert also runs every time.'
                : ' Only the selected experts do the feed-forward work.'),
          billions(active) + ' active',
          billions(total) + ' total',
        ]
      : [
          'Every token uses the same feed-forward network. Its projections expand the token vector and compress it back to the hidden dimension.',
          pretty(s.width) + ' in',
          pretty(m.intermediate) + ' hidden',
        ],
    attention: linear
      ? [
          'Gated DeltaNet folds the new token into a running summary. It updates the same memory at every step. Every fourth layer can look up individual tokens.',
          '16 Q/K heads',
          '32 value heads',
        ]
      : s.mla
        ? [
            'Multi-head latent attention stores a shared compressed vector and a separate positional key. Each head uses these to recover its attention result.',
            '512 latent',
            '64 position',
          ]
        : [
            (m.hybrid
              ? 'An index selects blocks of up to 2,048 tokens in total. Attention blends their values. '
              : 'Attention uses queries to find relevant tokens, then blends their values. ') +
              (s.groups === 1
                ? 'All query heads share a single KV head.'
                : s.groups === m.heads
                  ? 'Each query has its own KV head.'
                  : m.heads / s.groups + ' queries share each KV head.'),
            m.heads + ' queries',
            s.groups + ' KV heads',
          ],
    cache: [
      s.window
        ? 'Only the newest ' +
          s.window +
          ' positions stay in this example. Each new entry replaces the oldest once the window fills.'
        : s.mla
          ? 'Each cached position holds 576 values per layer in this MLA example. All query heads use the same compressed history.'
          : m.hybrid
            ? 'Only every fourth layer saves keys and values. Longer prompts grow that cache while the other layers keep a fixed-size summary.'
            : 'Stored keys and values let each new token attend to earlier ones. The meter above includes the entire reserved capacity.',
      pretty(filled) + ' used',
      pretty(capacity) + ' slots',
    ],
    embedding: [
      'Each token ID selects a row of learned numbers. This vector is the starting point for the first layer.',
      pretty(s.width) + ' values',
      formatName(s),
    ],
    stack: [
      m.hybrid
        ? 'Three layers update a running summary. The fourth reads individual tokens. Each layer then runs the routed experts and one shared expert.'
        : 'Each block repeats attention and a ' +
          (moe ? 'mixture of experts' : 'feed-forward network') +
          '. Every layer has its own weights and KV history.',
      gpuLayers + ' on GPU',
      s.cpu + ' on CPU',
    ],
    output: [
      'The output head gives vocabulary tokens a score. Temperature reshapes the probabilities, then Top-K and Top-P narrow this example to likely candidates.',
      'T = ' + s.temperature,
      'Top-K = ' + s.topK,
    ],
    mtp: [
      s.mtp
        ? 'After sampling a token, an extra head proposes future tokens. Verification keeps the matching prefix, corrects the first miss and discards later guesses.'
        : 'Enable multi-token prediction to propose and verify several future tokens in one pass.',
      s.mtp ? s.draft + ' draft slots' : 'Off',
      'Simulated',
    ],
    reasoning: [
      'Extra steps consume time and cache space before the first visible answer. This example uses a fixed token budget for each level.',
      s.effort,
      thinking(s) + ' extra tokens',
    ],
    bus: unified
      ? [
          'The CPU and GPU share a single pool of memory. Weights load once from SSD.',
          'Shared pool',
          'No PCIe copy',
        ]
      : [
          layer > gpuLayers
            ? 'This layer runs on the CPU and reads its weights from ' + s.backing + '.'
            : !moe
              ? 'Dense layers use a fixed set of weights. This example counts only expert transfers.'
              : !misses.length
                ? 'Every selected expert is already on the GPU. This layer can compute immediately.'
                : 'The GPU needs ' +
                  misses.length +
                  ' expert networks through RAM. Each incoming network replaces the least recently used idle expert.',
          cost.volume,
          cost.ms.toFixed(2) + ' ms est.',
        ],
    memory: [
      file
        ? 'This variant stores different components at different precisions. Routed experts average ' +
          expertBits(s).toFixed(2) +
          ' bits per weight including packing overhead.'
        : 'All stored parameters take space, including inactive experts. At ' +
          s.bits +
          ' bits, a billion weights need ' +
          size((1e9 * s.bits) / 8 / 2 ** 30) +
          '.',
      billions(total) + ' total',
      size(weights + (unified ? tableRAM : 0)) + (unified ? ' shared' : ' GPU'),
    ],
    activation: [
      'Temporary vectors hold intermediate results. Flash Attention processes small tiles, avoiding a full attention score matrix in GPU memory.',
      s.flash ? 'Flash on' : 'Flash off',
      size(activation),
    ],
    runtime: [
      'The runtime also needs memory for its execution context, kernels and working buffers. This demonstration reserves 0.75 GiB per GPU.',
      'Fixed budget',
      size(0.75 * s.cards),
    ],
  }
  const simple: Record<Part, string> = {
    embedding: 'Each piece of text has a number. Use it to find the pattern that starts the calculation.',
    attention: linear
      ? 'This layer keeps a short summary. Each new piece changes what it remembers.'
      : 'Each piece can look back at earlier pieces. It takes more clues from some than others.',
    cache: 'The model saves clues from earlier pieces here so it can use them again.',
    experts: moe
      ? m.hybrid
        ? 'The orange helpers work on this piece. One more helper works on every piece.'
        : 'Only the orange helpers work on this piece. Another piece can use different helpers.'
      : 'The same group works on every piece.',
    stack: 'Each layer takes the pattern from the last one and changes it a little more.',
    output: 'These bars show the chances of different next pieces. A taller bar means a better chance.',
    mtp: 'Guess several pieces at once, then check which ones fit.',
    reasoning: 'Spend extra turns working before showing the answer.',
    bus: unified
      ? 'Both processors can use the same numbers.'
      : 'If a helper is missing, copy its numbers into the GPU before it starts.',
    memory: 'The model keeps what it learned in these numbers. Using fewer bits for each one saves space.',
    activation: 'Temporary space holds the patterns while the model works.',
    runtime: 'The program needs a little room to run too.',
  }
  const [text, left, right] = info[part]
  const expert = part === 'experts' && moe
  const cpuLayer = layer > gpuLayers
  const grid = (count: number, lit: number, color: string) => (
    <div className="block-grid">
      {indices(count).map((i) => (
        <i key={i} style={{ background: i < lit ? color : undefined }} />
      ))}
    </div>
  )
  const hybridLayers = m.hybrid && (
    <>
      <div className="block-grid hybrid-layers">
        {indices(s.layers).map((i) => (
          <i
            key={i}
            title={`Layer ${i + 1} · ${(i + 1) % 4 ? 'Gated DeltaNet' : tokenLayer} · ${i < gpuLayers ? 'GPU' : 'CPU'}`}
            aria-current={layer === i + 1}
            style={{ opacity: i < gpuLayers ? 1 : 0.4 }}
          />
        ))}
      </div>
      <div className="grid-key row">
        <span>
          <i style={{ background: '#afa3fa' }} />
          Linear
        </span>
        <span>
          <i style={{ background: '#64cdb0' }} />
          {tokenLayer}
        </span>
      </div>
    </>
  )
  function visual() {
    switch (part) {
      case 'experts':
        return moe ? (
          <div>
            <div className="expert-grid" data-count={s.experts}>
              {indices(s.experts).map((id) => (
                <i
                  key={id}
                  data-highlight={hoverExpert === id}
                  onPointerEnter={() => onHoverExpert?.(id)}
                  onPointerLeave={() => onHoverExpert?.(undefined)}
                  title={`Expert ${id + 1} · ${selected.includes(id) ? 'Active' : 'Idle'} · ${cpuLayer || !resident.includes(id) ? s.backing : 'GPU'}`}
                  className={
                    pending && misses.includes(id)
                      ? 'needs-copy'
                      : selected.includes(id)
                        ? 'lit'
                        : cpuLayer || !resident.includes(id)
                          ? 'absent'
                          : ''
                  }
                />
              ))}
            </div>
            <div className="row grid-key">
              <span>
                <i className="lit" />
                {s.active} {pending ? 'selected' : 'active'}
              </span>
              <span>
                <i />
                {s.experts - s.active} idle
              </span>
              {s.cache < s.experts && !cpuLayer && (
                <span>
                  {pending && <i className="needs-copy" />}
                  {misses.length} {pending ? 'misses' : 'fetched'}
                </span>
              )}
            </div>
          </div>
        ) : (
          grid(64, 64, '#ffc099')
        )
      case 'output':
        return <Probabilities s={s} lesson={lesson} offset={offset} />
      case 'mtp':
        return <Drafts frame={frame} slots={s.draft} />
      case 'attention':
        if (linear) return hybridLayers
        if (s.mla)
          return (
            <div className="latent-key">
              <span>Latent · 512</span>
              <span>Position · 64</span>
            </div>
          )
        return (
          <svg viewBox="0 0 320 99" className="heads">
            {indices(m.heads).map((i) => {
              const x = (320 * (i + 0.5)) / m.heads
              const target = (320 * (Math.floor((i * s.groups) / m.heads) + 0.5)) / s.groups
              return (
                <g key={i}>
                  <line x1={x} y1={23} x2={target} y2={76} stroke="#9990d0" />
                  <rect x={x - 4} y="6" width="8" height="20" fill="#ad9ef5" rx="2" />
                </g>
              )
            })}
            {indices(s.groups).map((i) => (
              <rect
                key={i}
                x={(320 * (i + 0.5)) / s.groups - Math.min(21, 130 / s.groups)}
                y="74"
                height="20"
                rx="3"
                width={Math.min(42, 260 / s.groups)}
                fill="#65cbaa"
              />
            ))}
          </svg>
        )
      case 'cache':
        return (
          <>
            <div className="fill">
              <span style={{ width: (filled * 100) / capacity + '%' }} />
            </div>
            <small>
              {size((filled * s.batch * kvPerToken) / 2 ** 30)} written · {size(kv)} reserved
              {m.hybrid && (
                <>
                  <br />
                  {size(gpu.state)} state · {size(gpu.index)} index
                </>
              )}
            </small>
          </>
        )
      case 'stack':
        if (m.hybrid) return hybridLayers
        return (
          <div className="block-grid">
            {indices(s.layers).map((i) => (
              <i
                key={i}
                style={{ background: layer === i + 1 ? '#ff6720' : i < gpuLayers ? '#afa3fa' : undefined }}
              />
            ))}
          </div>
        )
      case 'reasoning':
        return (
          <div className="drafts">
            {indices(thinking(s)).map((i) => (
              <b className={i < (frame?.token ?? 0) ? 'yes' : ''} key={i}>
                {i + 1}
              </b>
            ))}
            <b>Answer</b>
          </div>
        )
      case 'bus':
        return (
          <div className="bus-details">
            {!!misses.length && (
              <>
                <small>Incoming → replaced</small>
                <div className="swaps">
                  {misses.map((id, i) => (
                    <div key={id} className="row">
                      <b>#{id + 1}</b>
                      <i />
                      <span>#{evicted[i] + 1}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        )
      case 'memory':
        return grid(64, (64 * expertBits(s)) / 16, '#aea0f9')
      case 'activation':
        return grid(64, s.flash ? 12 : 64, '#ffad70')
      case 'embedding':
        return grid(s.width / 64, s.width / 64, '#99bdf2')
      default:
        return null
    }
  }
  return (
    <section className="inspector">
      <div className="row">
        <h2>
          <ScanSearch /> Inspector
        </h2>
        {(expert || part === 'attention' || part === 'bus' || (part === 'stack' && m.hybrid)) && (
          <div className="layer-switch">
            <button aria-label="Previous layer" disabled={layer === 1} onClick={() => setLayer(layer - 1)}>
              <ChevronLeft />
            </button>
            Layer {layer}
            <button aria-label="Next layer" disabled={layer === s.layers} onClick={() => setLayer(layer + 1)}>
              <ChevronRight />
            </button>
          </div>
        )}
      </div>
      <h3>
        {part === 'attention' && m.hybrid ? (linear ? 'Gated DeltaNet' : tokenLayer + ' attention') : title}
        {expert && hoverExpert !== undefined && (
          <small>
            #{hoverExpert + 1} · {selected.includes(hoverExpert) ? 'active' : 'idle'} ·{' '}
            {cpuLayer || !resident.includes(hoverExpert) ? s.backing : 'GPU'}
          </small>
        )}
      </h3>
      {visual()}
      <p>{level === 0 ? simple[part] : text}</p>
      {part === 'attention' && location.hash !== '#attention' && (
        <a className="attention-demo-link" href="#attention">
          Try the “bank” example →
        </a>
      )}
      {level > 0 && (
        <div className="insight row">
          <b>{left}</b>
          <span>{right}</span>
        </div>
      )}
      <button
        className="details-link"
        onClick={() => {
          pause()
          setDetail(true)
        }}
      >
        View details <ArrowUpRight size={15} />
      </button>
      {detail && (
        <Dialog title={title} close={() => setDetail(false)}>
          <div className="details">
            {visual()}
            <p>{text}</p>
            {part === 'bus' && (
              <>
                <code>
                  {misses.length} experts × {pretty(ffn)} weights × {+expertBits(s).toFixed(2)} bits ÷ 8 ={' '}
                  {cost.volume}
                  <br />
                  At {s.link} GB/s → {cost.ms.toFixed(3)} ms
                </code>
                <p>
                  Transfer time assumes a serial copy at constant effective bandwidth. Advanced settings lets
                  you change that bandwidth under Runtime. The estimate covers the displayed sequence’s expert
                  weights.
                </p>
              </>
            )}
            {expert && (
              <>
                <p>
                  {m.name} routes tokens independently at each layer. Orange squares mark selected experts.
                  Blue squares are waiting for a transfer. Outlined idle squares live in {s.backing}.
                </p>
                <p>
                  Layer {layer} runs on the {cpuLayer ? 'CPU' : 'GPU'}.{' '}
                  {cpuLayer
                    ? 'Its weights come from ' + s.backing + '.'
                    : misses.length +
                      ' of the chosen experts needed a transfer in this example. The cache replaces the least recently used experts first.'}
                </p>
                {!cpuLayer && misses.length > 0 && (
                  <>
                    <code>
                      RAM → GPU · {misses.map((id) => '#' + (id + 1)).join(' ')}
                      <br />
                      GPU slots freed · {evicted.map((id) => '#' + (id + 1)).join(' ')}
                    </code>
                    <p>
                      At {s.link} GB/s, transferring {cost.volume} takes about {cost.ms.toFixed(2)} ms.
                    </p>
                  </>
                )}
                <code>
                  Weights per expert = 3 × {s.width} × {m.intermediate} = {pretty(ffn)}
                </code>
              </>
            )}
            {(part === 'memory' || part === 'stack' || part === 'embedding' || part === 'experts') && (
              <>
                {moe && (
                  <p>
                    The “A” in A3B describes roughly three billion active parameters in the original MoE
                    preset.{' '}
                    {m.hybrid
                      ? 'The estimate counts the output head, one input row and the shared and routed work across all layers.'
                      : 'Here the active count includes shared weights, embeddings and the selected networks across all layers.'}
                  </p>
                )}
                <code>
                  {formatName(s)} · {billions(total)} core {file ? '→' : '× ' + s.bits + ' bits ÷ 8 ≈'}{' '}
                  {size(weights + host - draftWeights)}
                  <br />
                  {m.hybrid && (
                    <>
                      N-grams +{size(ngram)} {s.tableOnDisk ? 'on SSD' : unified ? 'shared' : 'in RAM'} · MTP
                      +{size(draftWeights)}
                      <br />
                    </>
                  )}
                  {unified
                    ? size(weights + tableRAM) + ' shared weights'
                    : size(weights) + ' GPU · ' + size(host) + ' ' + s.backing}
                </code>
                {!file && !Number.isInteger(s.bits) && (
                  <p>
                    The GGUF estimate applies a single tensor type across the model, including block metadata.
                    Actual files can mix types and include padding and tokenizer data.
                  </p>
                )}
                <p>
                  At peak bandwidth, reading active GPU weights once would take about {readMs.toFixed(2)} ms.
                  This ideal lower bound excludes compute, cache reads, host transfers and the embedding
                  lookup.
                </p>
              </>
            )}
            {(part === 'attention' || part === 'cache') && (
              <>
                <p>
                  {s.mla
                    ? 'This hypothetical MLA variant uses direct queries, 128 content channels, 64 positional channels and 128 value channels per head. The cache stores a 512-element latent and a 64-element position key per token.'
                    : `Each key and value has ${m.headDim} elements. Each layer with a token cache stores one pair per KV head per token.`}
                </p>
                <code>
                  {cacheElements(s)} values × {gpu.kvLayers} layers × {s.kvBits / 8} bytes ={' '}
                  {pretty(kvPerToken)} bytes per token
                  <br />
                  {pretty(capacity)} slots × {s.batch} sequences → {size(kv)}
                </code>
                {m.hybrid && (
                  <p>
                    {gpu.linear} linear GPU layers keep {size(gpu.state)} of fixed state across this batch.{' '}
                    {gpu.kvLayers} GPU layers store token history.
                    {!s.mla && ' A separate index stores one 128-element FP16 key per four tokens.'}
                  </p>
                )}
              </>
            )}
            {part === 'output' && (
              <p>
                The five toy scores are 3.8, 2.7, 2.3, 1.6 and 1.0. We divide each by {s.temperature}, apply
                softmax over the top {s.topK}, keep a prefix covering {Math.round(s.topP * 100)}% of the
                probability and normalize again. The first draw always uses 0.56.
              </p>
            )}
            {part === 'mtp' && (
              <p>
                This optional teaching extension uses a scripted verification pass. Green tokens match, red
                marks the first mismatch, and gray proposals are dropped. Native MTP support and additional
                weight storage depend on the model.
              </p>
            )}
            {part === 'reasoning' && (
              <p>
                Low, medium and high add two, four or six simulated reasoning tokens. Real reasoning length
                varies by model and prompt.
              </p>
            )}
            {part === 'activation' && (
              <p>
                Scratch space assumes 512-token prefill chunks and FP16 intermediates. Disabling Flash
                Attention adds a score tensor for each query head, batch element, chunk position and context
                slot.
              </p>
            )}
            {part === 'runtime' && (
              <p>
                Actual runtime use depends on the GPU driver, engine, and allocation strategy. The model uses
                this constant to isolate changes in the other components.
              </p>
            )}
          </div>
        </Dialog>
      )}
    </section>
  )
}
