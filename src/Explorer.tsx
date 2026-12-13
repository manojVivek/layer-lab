import { Credit } from './Credit'
import { DetailSelect, useLevel } from './Detail'
import { useState, useEffect, type ReactNode } from 'react'
import {
  ArrowLeft,
  ArrowUpRight,
  ArrowRight,
  AudioWaveform,
  Boxes,
  ChevronDown,
  ChevronRight,
  Columns3,
  Layers,
  Lightbulb,
  Network,
  Pause,
  Play,
  Repeat,
  Rows3,
  ScanLine,
  Workflow,
} from 'lucide-react'
import { Slider, Segments, type ControlsProps, type Update } from './Controls'
import {
  attentionSettings,
  attentionName,
  billions,
  ggufTypes,
  gib,
  measure,
  models,
  preset,
  pretty,
  size,
  type Settings,
} from './simulation'
import { pageTable, prefixReuse, schedule, speculation } from './experiments'
import {
  Attention,
  Experts,
  WindowMask,
  History,
  Packing,
  Prefix,
  Pages,
  Batches,
  Speculation,
} from './Diagrams'
import './explorer.css'

const topics = [
  {
    id: 'attention',
    name: 'Attention heads',
    icon: Network,
    group: 'Architecture',
    question: 'What happens to the KV cache when query heads share information?',
    source: 'Grouped-query attention',
    url: 'https://arxiv.org/abs/2305.13245',
  },
  {
    id: 'experts',
    name: 'Dense vs MoE',
    icon: Workflow,
    group: 'Architecture',
    question: 'How can a 30B model use fewer parameters per token than an 8B model?',
    source: 'Mixture of experts',
    url: 'https://arxiv.org/abs/2101.03961',
  },
  {
    id: 'window',
    name: 'Sliding window',
    icon: ScanLine,
    group: 'Architecture',
    question: 'Which earlier tokens can this layer read directly?',
    source: 'Mistral 7B',
    url: 'https://arxiv.org/abs/2310.06825',
  },
  {
    id: 'hybrid',
    name: 'Hybrid & state space',
    icon: AudioWaveform,
    group: 'Architecture',
    question: 'How does memory grow when some layers keep a running state?',
    source: 'Jamba',
    url: 'https://arxiv.org/abs/2403.19887',
  },
  {
    id: 'quantization',
    name: 'GGUF quantization',
    icon: Boxes,
    group: 'Storage',
    question: 'How many bytes does a quantized block actually occupy?',
    source: 'GGML block layouts',
    url: 'https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h',
  },
  {
    id: 'speculation',
    name: 'Speculative decoding',
    icon: Repeat,
    group: 'Inference',
    question: 'How many tokens can a target model confirm in one pass?',
    source: 'Speculative decoding',
    url: 'https://arxiv.org/abs/2211.17192',
  },
  {
    id: 'prefix',
    name: 'Prefix caching',
    icon: Layers,
    group: 'Inference',
    question: 'What can a second request reuse when one word in its prompt changes?',
    source: 'vLLM prefix caching',
    url: 'https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/',
  },
  {
    id: 'pages',
    name: 'PagedAttention',
    icon: Columns3,
    group: 'Inference',
    question: 'How can a single sequence use separate blocks of GPU memory?',
    source: 'PagedAttention',
    url: 'https://arxiv.org/abs/2309.06180',
  },
  {
    id: 'batches',
    name: 'Continuous batching',
    icon: Rows3,
    group: 'Inference',
    question: 'When can the next request take a slot that just became free?',
    source: 'Continuous batching',
    url: 'https://huggingface.co/docs/transformers/continuous_batching',
  },
] as const
type Topic = (typeof topics)[number]

export function explorerTopic() {
  return topics.find((t) => location.hash === '#explore/' + t.id)
}

function Scrubber({
  label,
  value,
  max,
  set,
  min = 1,
  display,
}: {
  label: string
  value: number
  max: number
  set: (n: number) => void
  min?: number
  display?: string
}) {
  const [playing, play] = useState(false)
  useEffect(() => {
    if (!playing) return
    if (value >= max) {
      play(false)
      return
    }
    const timer = setTimeout(() => set(value + 1), Math.max(260, Math.min(1100, 6400 / max)))
    return () => clearTimeout(timer)
  }, [playing, value, max, set])
  function toggle() {
    if (!playing && value >= max) set(min)
    play(!playing)
  }
  return (
    <div className="scrubber">
      <button aria-label={playing ? 'Pause experiment' : 'Play experiment'} onClick={toggle}>
        {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
      </button>
      <Slider
        label={label}
        min={min}
        max={max}
        value={value}
        display={display}
        onChange={(n) => {
          play(false)
          set(n)
        }}
      />
    </div>
  )
}

type Figure = {
  title: string
  caption: string
  art: ReactNode
  metric: string
  value: string
  amount: number
}
function Experiment({
  topic,
  controls,
  left,
  right,
  children,
  apply,
  scale = Math.max(left.amount, right.amount) || 1,
}: {
  topic: Topic
  controls: ReactNode
  left: Figure
  right: Figure
  children: ReactNode
  apply?: () => void
  scale?: number
}) {
  const level = useLevel()
  return (
    <div className="experiment">
      <div className="experiment-heading">
        <div>
          <h1>{topic.name}</h1>
          <p>{topic.question}</p>
        </div>
        {apply && (
          <button className="primary" onClick={apply}>
            Apply to simulator <ArrowRight />
          </button>
        )}
      </div>
      <div className="lab-controls">{controls}</div>
      <div className="figures">
        {[left, right].map((f, i) => (
          <section key={i} className="experiment-card">
            <div className="figure-heading">
              <h2>{f.title}</h2>
              {level > 0 && <small>{f.caption}</small>}
            </div>
            <svg
              viewBox="0 0 440 300"
              className="experiment-art"
              role="img"
              aria-label={f.title + ' · ' + f.caption + ' · ' + f.metric + ' ' + f.value}
            >
              {f.art}
            </svg>
            <div className="figure-metric">
              <div className="row">
                <span>{f.metric}</span>
                <b>{f.value}</b>
              </div>
              <div className={level >= 2 ? 'fine-meter' : ''}>
                <i style={{ width: (f.amount * 100) / scale + '%' }} />
              </div>
              {level >= 2 && (
                <div className="ratio-scale">
                  <span>{((100 * f.amount) / scale).toFixed(1)}% of scale</span>
                  {level === 3 && left.amount > 0 && (
                    <span>{(f.amount / left.amount).toFixed(3)}× reference</span>
                  )}
                </div>
              )}
            </div>
          </section>
        ))}
      </div>
      <div className="lab-insight">
        <Lightbulb />
        <div>{children}</div>
      </div>
      <div className="lab-sources">
        <a href={topic.url} target="_blank" rel="noreferrer">
          {topic.source} <ArrowUpRight />
        </a>
        {topic.id === 'attention' && (
          <a href="https://arxiv.org/abs/2405.04434" target="_blank" rel="noreferrer">
            DeepSeek-V2 <ArrowUpRight />
          </a>
        )}
        {topic.id === 'quantization' && (
          <a href="https://huggingface.co/docs/hub/gguf" target="_blank" rel="noreferrer">
            GGUF format <ArrowUpRight />
          </a>
        )}
      </div>
    </div>
  )
}

type Props = ControlsProps & { topic: Topic }
function AttentionLab({ s, update, topic }: Props) {
  const [type, setType] = useState(attentionName(s) === 'MHA' ? 'GQA' : attentionName(s))
  const [exponent, setExponent] = useState(Math.log2(s.context / 1024))
  const context = 1024 * 2 ** exponent
  const m = models[s.model]
  const [focus, setFocus] = useState(0)
  const settings = (name: string) => ({
    ...s,
    ...attentionSettings(s, name),
    context,
    window: 0,
    prefix: Math.min(s.prefix, context - 32),
  })
  const variant = settings(type)
  const base = settings('MHA')
  const ratio = measure(variant).gpu.cache / measure(base).gpu.cache
  function figure(name: string, caption: string, config: Settings): Figure {
    const amount = measure(config).gpu.cache
    return {
      title: name,
      caption,
      art: <Attention s={config} focus={focus} />,
      amount,
      value: size(amount),
      metric: 'GPU cache',
    }
  }
  const captions: Record<string, string> = {
    GQA: 'Grouped-query attention',
    MQA: 'Multi-query attention',
    MLA: 'Multi-head latent attention',
  }
  return (
    <Experiment
      topic={topic}
      scale={measure({ ...base, context: 32768 }).gpu.cache}
      apply={() => update(variant, 'attention')}
      controls={
        <>
          <Segments
            label="Attention variant"
            options={['GQA', 'MQA', 'MLA']}
            value={type}
            onChange={setType}
          />
          <Slider
            label="Context length"
            min={0}
            max={5}
            value={exponent}
            display={context / 1024 + 'K'}
            onChange={setExponent}
          />
        </>
      }
      left={figure('MHA', 'Multi-head attention', base)}
      right={figure(type, captions[type], variant)}
    >
      <h3>
        {+(100 * (1 - ratio)).toFixed(1)}% less cache with {type}
      </h3>
      <p>
        <a href="#attention" className="attention-demo-link">
          See how context changes “bank” →
        </a>{' '}
        Each query looks for relevant keys (K) and reads their values (V).{' '}
        {type === 'MLA'
          ? 'Each position stores one compressed vector and a positional key shared across heads. This illustrative layout uses DeepSeek-V2’s latent and positional widths.'
          : 'Orange lines show which queries share a pair. Each pair serves ' +
            m.heads / variant.groups +
            ' queries with ' +
            type +
            '.'}
      </p>
      <p>
        Both bars use MHA at 32K as the full scale. Applying this example reserves the full {context / 1024}K
        context across {measure(variant).gpu.kvLayers} GPU attention layers at {s.kvBits} bits and batch size{' '}
        {s.batch}.
        {m.hybrid &&
          ' Both bars include the fixed state of the linear layers. Sparse attention also stores an index.'}
      </p>
      <Scrubber
        label="Trace query head"
        min={0}
        max={m.heads - 1}
        value={focus}
        display={focus + 1 + ' / ' + m.heads}
        set={setFocus}
      />
    </Experiment>
  )
}

function ExpertsLab({ s, topic, update }: Props) {
  const [active, setActive] = useState(s.active || 8)
  const [step, setStep] = useState(1)
  const dense = preset(s, 1)
  const moe = { ...preset(s, 0), active }
  const figure = (config: Settings): Figure => {
    const { m, active, total } = measure(config)
    return {
      title: config.experts ? 'Mixture of experts' : 'Dense',
      caption: m.name + ' · ' + billions(total) + ' total',
      art: <Experts s={config} step={step} />,
      amount: active,
      metric: 'Active per token',
      value: billions(active),
    }
  }
  return (
    <Experiment
      topic={topic}
      apply={() => update(moe, 'experts')}
      controls={
        <>
          <Slider
            label="Active experts"
            value={active}
            min={1}
            max={16}
            display={active + ' / 128'}
            onChange={setActive}
          />
          <Scrubber label="Token position" value={step} max={8} set={setStep} />
        </>
      }
      left={figure(dense)}
      right={figure(moe)}
    >
      <h3>
        {active} of the 128 experts {active === 1 ? 'runs' : 'run'} in each layer
      </h3>
      <p>
        A3B means about three billion active parameters per token at the original eight-expert setting. Play
        the trace to see which experts layer 1 picks for each token. The count includes shared weights across
        the model. Applying this example loads the full MoE preset with {active} selected experts.
      </p>
    </Experiment>
  )
}

function WindowLab({ topic, update, s }: Props) {
  const [width, setWidth] = useState(s.window || 6)
  const [position, setPosition] = useState(12)
  function figure(window: number): Figure {
    const amount = Math.min(position, window)
    return {
      title: window === 16 ? 'Full attention' : 'Sliding window',
      caption: window === 16 ? 'All earlier positions' : 'Up to ' + window + ' positions',
      art: <WindowMask window={window} step={position} />,
      metric: 'Visible positions',
      amount,
      value: amount + ' / ' + position,
    }
  }
  return (
    <Experiment
      topic={topic}
      apply={() => update({ window: width }, 'cache')}
      controls={
        <>
          <Segments label="Window size" options={[6, 12]} value={width} onChange={setWidth} />
          <Scrubber label="Query position" value={position} max={16} set={setPosition} />
        </>
      }
      scale={16}
      left={figure(16)}
      right={figure(width)}
    >
      <h3>
        {Math.max(0, position - width)} {position - width === 1 ? 'position' : 'positions'} outside the
        current window
      </h3>
      <p>
        Each row is a token. Orange marks the positions it reads, including itself. Green shows earlier reads.
        The rolling cache can reclaim older slots. Information from earlier tokens can still pass through
        intermediate layers.
      </p>
    </Experiment>
  )
}

function HybridLab({ topic }: Props) {
  const [layers, setLayers] = useState(2)
  const [tokens, setTokens] = useState(20)
  const figure = (attention: number): Figure => {
    const amount = (attention * tokens * 1024 + (8 - attention) * 4096) * 2
    return {
      title: attention === 8 ? 'Transformer' : attention ? 'Hybrid' : 'State space',
      caption:
        attention === 8
          ? 'Attention in every layer'
          : attention
            ? 'Interleaved layer types'
            : 'Recurrent state in every layer',
      metric: 'History storage',
      amount,
      value: pretty(amount / 1024) + ' KiB',
      art: <History tokens={tokens} attention={attention} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      controls={
        <>
          <Segments
            label="Attention layers"
            value={layers}
            options={[0, 2, 4]}
            display={(n) => n + ' of 8'}
            onChange={setLayers}
          />
          <Scrubber label="Sequence length" value={tokens} max={32} set={setTokens} />
        </>
      }
      scale={8 * 32 * 2048}
      left={figure(8)}
      right={figure(layers)}
    >
      <h3>{layers ? layers * 2 + ' KiB of growth per token' : 'Fixed memory as the sequence grows'}</h3>
      <p>
        Mint layers retain keys and values for every position. Purple state-space layers update a fixed-size
        summary in place. This eight-layer example allocates 2 KiB per attention position per layer and 8 KiB
        per recurrent layer. For short sequences the fixed state can cost more.
      </p>
    </Experiment>
  )
}

function QuantizationLab({ s, topic, update }: Props) {
  const [type, setType] = useState(ggufTypes.find((t) => t.bytes / 32 === s.bits)?.name ?? 'Q4_K')
  const [scope, setScope] = useState('Model')
  const format = ggufTypes.find((t) => t.name === type)!
  const bpw = format.bytes / 32
  const { total, firstLayer, ffn, m } = measure(s)
  const unit = s.experts ? 'One expert' : 'One FFN'
  const weights = scope === 'Model' ? total : scope === 'One layer' ? firstLayer : ffn
  const payload = Number(type[1]) * 32
  function figure(bytes: number): Figure {
    const amount = (weights * bytes) / 256 / gib
    return {
      title: bytes === 512 ? 'FP16' : format.name,
      caption: bytes / 32 + ' bits per weight',
      metric: 'Weight storage',
      value: size(amount),
      amount,
      art: <Packing bytes={bytes} payload={bytes === 512 ? 512 : payload} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      apply={() => update({ bits: bpw }, 'memory')}
      controls={
        <>
          <Segments
            label="GGUF tensor type"
            options={ggufTypes.map((t) => t.name)}
            value={type}
            onChange={setType}
          />
          <Segments
            label="Weights to measure"
            options={['Model', 'One layer', unit]}
            display={(v) => (m.hybrid && v === 'One layer' ? 'Layer 1' : v)}
            value={scope}
            onChange={setScope}
          />
        </>
      }
      left={figure(512)}
      right={figure(format.bytes)}
    >
      <h3>{format.bytes - payload} extra bytes per 256 weights</h3>
      <p>
        Purple tiles store weights. Orange tiles store block metadata such as scales. GGUF is the file format.
        Recipes such as Q4_K_M mix tensor types, so actual file sizes vary. The chart measures{' '}
        {pretty(weights)} weights. Applying the format uses {bpw} bits per weight across the entire{' '}
        {models[s.model].name} configuration.
      </p>
    </Experiment>
  )
}

function SpeculationLab({ topic }: Props) {
  const [depth, setDepth] = useState(3)
  const [miss, setMiss] = useState(1)
  const [step, setStep] = useState(1)
  const rounds = speculation(depth, miss)
  const round = rounds[step - 1]
  const figure = (serial: boolean): Figure => {
    const amount = serial ? round.end : step
    return {
      title: serial ? 'Autoregressive' : 'Speculative',
      caption: serial ? 'One target call per token' : 'Draft, verify, commit',
      metric: 'Target calls',
      amount,
      value: String(amount),
      art: <Speculation serial={serial} round={round} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      controls={
        <>
          <Segments
            label="Draft length"
            options={[2, 3, 4]}
            value={depth}
            onChange={(v) => {
              setDepth(v)
              setMiss(1)
              setStep(1)
            }}
          />
          <Segments
            label="First draft error"
            options={[0, 1, depth]}
            value={miss}
            display={(v) => (v === depth ? 'None' : '#' + (v + 1))}
            onChange={(v) => {
              setMiss(v)
              setStep(1)
            }}
          />
        </>
      }
      scale={8}
      left={figure(true)}
      right={figure(false)}
    >
      <h3>
        {round.accepted} draft {round.accepted === 1 ? 'token' : 'tokens'} accepted in round {step}
      </h3>
      <p>
        A separate draft model proposes tokens here. The simulator’s MTP example uses prediction heads in the
        same model. The target checks them in parallel. Greedy decoding keeps the matching prefix, corrects
        the first error and drops later guesses. A full match can yield a bonus token. The draft model also
        takes time, so call savings alone cannot predict speedup.
      </p>
      <Scrubber label="Verification round" value={step} max={rounds.length} set={setStep} />
    </Experiment>
  )
}

function PrefixLab({ topic }: Props) {
  const [block, setBlock] = useState(2)
  const [match, setMatch] = useState(5)
  const count = prefixReuse(match, block)
  function figure(shared: number, enabled: boolean): Figure {
    const amount = 8 - prefixReuse(shared, block)
    return {
      title: enabled ? 'Warm cache' : 'Cold cache',
      caption: enabled ? 'Earlier prompt retained' : 'Earlier prompt evicted',
      metric: 'Recomputed tokens',
      amount,
      value: amount + ' / 8',
      art: <Prefix shared={match} block={block} enabled={enabled} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      controls={
        <>
          <Segments label="Block size" options={[1, 2, 4]} value={block} onChange={setBlock} />
          <Scrubber label="Matching prefix" min={0} max={7} value={match} set={setMatch} />
        </>
      }
      left={figure(0, false)}
      right={figure(match, true)}
    >
      <h3>
        {count} cached {count === 1 ? 'position' : 'positions'} can be reused
      </h3>
      <p>
        Red marks the changed word after {match} matching {match === 1 ? 'word' : 'words'}. This example
        treats words as tokens and reuses only complete blocks. Once one word changes, even identical later
        words have a different history. Prefix reuse saves prompt processing work.
      </p>
    </Experiment>
  )
}

function PageLab({ topic }: Props) {
  const [block, setBlock] = useState(4)
  const [tokens, setTokens] = useState(6)
  function figure(paged: boolean): Figure {
    const allocation = pageTable(tokens, block, paged)
    return {
      title: paged ? 'PagedAttention' : 'Contiguous reserve',
      caption: paged ? 'Allocate blocks on demand' : 'Reserve space for 16 tokens',
      metric: 'Slots reserved',
      value: allocation.reserved + ' / 16',
      amount: allocation.reserved,
      art: <Pages paged={paged} block={block} tokens={tokens} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      controls={
        <>
          <Segments label="Tokens per block" options={[2, 4, 8]} value={block} onChange={setBlock} />
          <Scrubber label="Sequence length" value={tokens} max={16} set={setTokens} />
        </>
      }
      left={figure(false)}
      right={figure(true)}
    >
      <h3>Unused slots inside allocated pages · {pageTable(tokens, block, true).unused}</h3>
      <p>
        Follow each logical block to its physical location. The block table preserves token order even when
        memory is scattered. Each dashed slot can serve another request. Smaller pages limit wasted space but
        require more table entries.
      </p>
    </Experiment>
  )
}

function BatchingLab({ topic }: Props) {
  const [slots, setSlots] = useState(2)
  const [tick, setTick] = useState(4)
  const max = schedule(slots, false).ticks
  function figure(continuous: boolean): Figure {
    const { jobs } = schedule(slots, continuous)
    const done = jobs.filter((j) => j.end <= tick).length
    return {
      title: continuous ? 'Continuous batching' : 'Static batching',
      caption: continuous ? 'Refill each free slot' : 'Wait for the whole group',
      metric: 'Requests complete',
      amount: done,
      value: done + ' / 6',
      art: <Batches tick={tick} slots={slots} continuous={continuous} max={max} />,
    }
  }
  return (
    <Experiment
      topic={topic}
      controls={
        <>
          <Segments
            label="Concurrent slots"
            value={slots}
            options={[2, 3, 4]}
            onChange={(v) => {
              setSlots(v)
              setTick(1)
            }}
          />
          <Scrubber label="Decode step" value={tick} max={max} set={setTick} />
        </>
      }
      scale={6}
      left={figure(false)}
      right={figure(true)}
    >
      <h3>{max - schedule(slots, true).ticks} fewer steps to finish this queue</h3>
      <p>
        Each letter represents one request. Each occupied slot produces one token per tick. Watch short
        requests finish and their slots refill. This example starts with all six requests waiting and assumes
        equal time per step.
      </p>
    </Experiment>
  )
}

const labs = {
  attention: AttentionLab,
  experts: ExpertsLab,
  window: WindowLab,
  hybrid: HybridLab,
  quantization: QuantizationLab,
  speculation: SpeculationLab,
  prefix: PrefixLab,
  pages: PageLab,
  batches: BatchingLab,
}

export function Explorer({
  topic,
  s,
  update,
  close,
}: {
  topic: Topic
  s: Settings
  update: Update
  close: () => void
}) {
  const Lab = labs[topic.id]
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [topic])
  return (
    <div className="explorer">
      <header>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          LayerLab
        </div>
        <span className="subtitle">Architecture explorer</span>
        <DetailSelect />
        <button className="exit-lab" aria-label="Back to simulator" onClick={close}>
          <ArrowLeft />
          Back to simulator
        </button>
      </header>
      <div className="lab-layout">
        <div className="topic-list">
          {topics.map((t, i) => (
            <div key={t.id}>
              {topics[i - 1]?.group !== t.group && <h3>{t.group}</h3>}
              <a href={'#explore/' + t.id} aria-current={t.id === topic.id ? 'page' : undefined}>
                <t.icon />
                {t.name}
                {t.id === topic.id && <ChevronRight />}
              </a>
            </div>
          ))}
        </div>
        <main>
          <div className="lab-picker select-wrap">
            <select
              aria-label="Experiment"
              value={topic.id}
              onChange={(e) => (location.hash = 'explore/' + e.target.value)}
            >
              {topics.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
            <ChevronDown />
          </div>
          <Lab key={topic.id} topic={topic} s={s} update={update} />
          <Credit />
        </main>
      </div>
    </div>
  )
}
