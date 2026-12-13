import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Analytics } from '@vercel/analytics/react'
import {
  Flag,
  BookOpen,
  Compass,
  Columns2,
  Cpu,
  Workflow,
  Play,
  Pause,
  StepBack,
  StepForward,
  RotateCcw,
  ChevronDown,
  Minus,
  Plus,
  Maximize,
  Minimize,
  Scan,
  Box,
  MemoryStick,
  Pencil,
  ArrowRight,
  SlidersHorizontal,
  ScanSearch,
  X,
  Check,
  MousePointer2,
} from 'lucide-react'
import { checkpoints } from './checkpoints'
import { Weights } from './Weights'
import { Hardware } from './Hardware'
import { estimate, milliseconds } from './performance'
import { Flow } from './Flow'
import { Drafts } from './TokenCharts'
import {
  initial,
  measure,
  bankLesson,
  formatName,
  configure,
  models,
  devices,
  preset,
  trace,
  lessons,
  type Part,
  type Settings,
  type Run,
  size,
  billions,
  transfer,
} from './simulation'
import { Dialog, Parameters, type Update } from './Controls'
import { Inspector, GpuStats } from './Inspector'
import { MemoryMap, ModelMap, type MapProps } from './Map'
import '@fontsource-variable/inter'
import '@fontsource/ibm-plex-mono/latin-500.css'
import './style.css'
import { Race } from './Race'
import { challenger } from './raceTiming'
import { DetailProvider, DetailSelect } from './Detail'
import { Journey } from './Journey'
import { Credit } from './Credit'
import { Explorer, explorerTopic } from './Explorer'

function Guide({ close }: { close: () => void }) {
  return (
    <Dialog title="Quick guide" close={close}>
      <div className="guide">
        <p>
          Follow a token from the blue embedding plate through attention and the orange experts to the output
          head. Each plate represents a logical operation. Use Memory to see storage proportions.
        </p>
        <h3>
          <Workflow /> Follow a token
        </h3>
        <p>
          Flow opens the token journey. Tap a piece to see its ID, use Next to follow the calculation or jump
          to a stage. Detail changes the diagrams across the app. At Research scientist level, See math opens
          the worked example.
        </p>
        <h3>
          <Compass /> Explore architectures
        </h3>
        <p>
          Open Explorer to compare two diagrams. Play a trace or drag the slider to follow one change at a
          time. Apply to simulator brings supported settings back to the GPU map.
        </p>
        <h3>
          <MousePointer2 /> Select a component
        </h3>
        <p>
          Click any layer or memory category. The inspector shows how it works. Use the layer arrows to
          inspect different routing choices.
        </p>
        <h3>
          <Play /> Run an example
        </h3>
        <p>
          Choose a sample prompt and run inference. Flow slows down layer 1, then visits every layer. Click a
          tick to pause there. Switch to Model or Memory at any point to follow the same pass.
        </p>
        <h3>
          <SlidersHorizontal /> Try an experiment
        </h3>
        <p>
          Reduce the expert cache to 16 to see RAM transfers. In Advanced settings under Runtime, try a
          six-token sliding window and watch the oldest entries leave the cache. Switch on multi-token
          prediction to see draft tokens accepted and corrected. Compare keeps the current setup as your
          reference.
        </p>
        <h3>
          <Cpu />
          Explore hardware
        </h3>
        <p>
          Open Hardware, choose one, two or four GPUs, then load the weights from SSD. Run inference to follow
          each device. Select a GPU to jump to its first layer. Configure changes the bandwidth and compute
          assumptions.
        </p>
        <h3>Race two setups</h3>
        <p>
          Open Race to run the same prompt and output length on two setups. Choose By time to see which one
          produces tokens sooner. Choose By token to compare the time each takes to reach the same word piece.
          Click a white tick to pause at an arrival. The race uses warm Hardware estimates and distributes
          each pass across layers for playback. The colored bars include expert copies and CPU work.
        </p>
        <h3>Compare real downloads</h3>
        <p>
          Choose Qwen4, pick an Unsloth variant and open Memory → Weights. Select a component to follow it
          from parameter count through compression to memory. Compare lets you change the variant and hardware
          independently. Named variants use measured tensor sizes, with layer and expert sizes averaged within
          groups. Changing geometry switches to a custom estimate. The M4 Max models 64 GiB shared by CPU and
          GPU. Leave space for macOS. SSD lookup latency and OS page caching are omitted.
        </p>
        <h3>How the simulation works</h3>
        <p>
          Presets use Qwen3 and Qwen4 text architectures. The simulator estimates packed weights, reserved KV
          capacity, temporary activations and runtime overhead in GiB. GGUF estimates include block metadata.
          Custom integer formats use ideal bit packing. Engines may add padding and extra buffers.
        </p>
        <p>
          Qwen4 repeats three Gated DeltaNet layers and one sparse attention layer. Linear layers keep FP32
          state and FP16 convolution history. Sparse layers retain token history and use a small index to
          select up to 2,048 tokens. The 35B estimate covers the text backbone. We place the separate 20.48B
          n-gram table in memory or on SSD. MTP loads a separate 0.86B draft layer. Vision weights are
          excluded. Flow uses the same simplified attention lesson for all presets.
        </p>
        <p>
          The PCIe estimate divides packed expert bytes by the selected effective bandwidth. It tracks one
          representative sequence and one routing pass per prediction cycle. Prefill and draft verification
          are grouped. Transfer time excludes CPU computation and activation traffic.
        </p>
        <p>
          Routing, example tokens and scores are illustrative. The sample prompts use precomputed Qwen3 token
          IDs. Token journey uses a six-number network with example weights and a separate set of five example
          output scores. The bank example uses a hand-built attention head with two labeled features for water
          and money. Real models learn their own features. Sample continuations are scripted. Playback speed
          is for learning. The reasoning budget and MTP verification are teaching extensions. MTP shares the
          output projection here. Playback also works for over-capacity configurations.
        </p>
        <div className="sources">
          <a
            href="https://huggingface.co/Qwen/Qwen3-8B/blob/main/tokenizer.json"
            target="_blank"
            rel="noreferrer"
          >
            Tokenizer ↗
          </a>
          <a href="https://huggingface.co/Qwen/Qwen3-30B-A3B" target="_blank" rel="noreferrer">
            MoE preset ↗
          </a>
          <a href="https://huggingface.co/Qwen/Qwen3-8B" target="_blank" rel="noreferrer">
            8B ↗
          </a>
          <a href="https://huggingface.co/Qwen/Qwen3-1.7B" target="_blank" rel="noreferrer">
            1.7B ↗
          </a>
          <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B" target="_blank" rel="noreferrer">
            Qwen4 ↗
          </a>
          <a
            href="https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/"
            target="_blank"
            rel="noreferrer"
          >
            RTX 5060 Ti ↗
          </a>
          <a href="https://support.apple.com/en-us/121553" target="_blank" rel="noreferrer">
            M4 Max ↗
          </a>
          <a href="https://unsloth.ai/docs/models/qwen4" target="_blank" rel="noreferrer">
            Unsloth ↗
          </a>
          <a href="https://arxiv.org/abs/2412.19437" target="_blank" rel="noreferrer">
            MTP ↗
          </a>
        </div>
      </div>
    </Dialog>
  )
}

function Comparison({
  s,
  close,
  apply,
  lesson,
}: {
  s: Settings
  close: () => void
  apply: (s: Settings) => void
  lesson: number
}) {
  const [variant, setVariant] = useState(s)
  const [part, setPart] = useState<Part>('experts')
  const [step, setStep] = useState(0)
  const [comparison, setComparison] = useState(models[s.model].hybrid ? 'Weights' : 'Model')
  const runs = useMemo(() => [trace(s, lesson), trace(variant, lesson)], [s, variant, lesson])
  const max = Math.max(...runs.map((run) => run.frames.length))
  return (
    <Dialog title="Compare configurations" close={close} wide>
      <div className="compare">
        <div className="variant-settings">
          <h3>Adjust variant</h3>
          <Parameters
            lesson={lesson}
            compact
            s={variant}
            update={(change, id) => {
              setVariant(configure(variant, change))
              setStep(0)
              setPart(id)
            }}
          />
        </div>
        <div className="compare-body">
          <div className="compare-tabs">
            <div className="tabs">
              {['Model', 'Weights', 'Memory'].map((tab) => (
                <button key={tab} aria-pressed={comparison === tab} onClick={() => setComparison(tab)}>
                  {tab}
                </button>
              ))}
            </div>
            {comparison === 'Weights' && (
              <button className="primary" onClick={() => apply(variant)}>
                Use variant
              </button>
            )}
          </div>
          <div className={'twins' + (comparison === 'Weights' ? ' with-weights' : '')}>
            {[s, variant].map((value, i) => {
              const run = runs[i]
              const report = estimate(value, run)
              const calc = report.layout
              const frame = run.frames[Math.min(step, run.frames.length) - 1]
              const props = { s: value, part, select: setPart, frame, layer: frame?.layer ?? 1 }
              return (
                <div key={i}>
                  <h3>{i ? 'Variant' : 'Reference'}</h3>
                  <small>
                    {calc.m.name} · {formatName(value)} · {value.cards} × {calc.device.name}
                  </small>
                  {comparison === 'Weights' ? (
                    <Weights key={value.model} s={value} />
                  ) : comparison === 'Memory' ? (
                    <MemoryMap {...props} compact />
                  ) : (
                    <ModelMap {...props} />
                  )}
                  {comparison !== 'Weights' && (
                    <>
                      <b>
                        {size(calc.used)} · {billions(calc.active)} active
                      </b>
                      <p>
                        {frame?.action ?? 'Ready'} ·{' '}
                        {calc.unified
                          ? 'Unified memory'
                          : transfer(value, frame?.copied ?? 0).ms.toFixed(2) + ' ms PCIe est.'}
                      </p>
                      <p>
                        {calc.exceeds
                          ? 'Over memory capacity'
                          : milliseconds(report.ttft) +
                            ' first token · ' +
                            report.rate.toFixed(1) +
                            ' tok/s · ' +
                            size(calc.largest.peak) +
                            ' peak'}
                      </p>
                      <div className="compare-text">{run.words.slice(0, frame?.offset ?? 0).join(' ')}</div>
                    </>
                  )}
                </div>
              )
            })}
          </div>
          {comparison !== 'Weights' && (
            <div className="row compare-actions">
              <button
                className="icon"
                aria-label="Previous comparison step"
                disabled={!step}
                onClick={() => setStep(step - 1)}
              >
                <StepBack />
              </button>
              <input
                type="range"
                min="0"
                max={max}
                value={step}
                aria-label="Comparison step"
                style={{ backgroundSize: (step / max) * 100 + '% 4px, 100% 4px' }}
                onChange={(e) => setStep(+e.target.value)}
              />
              <button
                className="icon"
                aria-label="Next comparison step"
                disabled={step === max}
                onClick={() => setStep(step + 1)}
              >
                <StepForward />
              </button>
              <button className="primary" onClick={() => apply(variant)}>
                Use variant
              </button>
            </div>
          )}
        </div>
      </div>
    </Dialog>
  )
}

type View = 'model' | 'memory' | 'flow' | 'hardware' | 'race'
function Toolbar({
  view,
  setView,
  expanded,
  setExpanded,
}: {
  view: View
  setView: (v: View) => void
  expanded: boolean
  setExpanded: (v: boolean) => void
}) {
  return (
    <div className="toolbar row">
      <div className="view-select">
        <button aria-pressed={view === 'model'} onClick={() => setView('model')}>
          <Box />
          Model
        </button>
        <button aria-pressed={view === 'flow'} onClick={() => setView('flow')}>
          <Workflow />
          Flow
        </button>
        <button aria-pressed={view === 'memory'} onClick={() => setView('memory')}>
          <MemoryStick />
          Memory
        </button>
        <button aria-pressed={view === 'hardware'} onClick={() => setView('hardware')}>
          <Cpu />
          Hardware
        </button>
        <button aria-pressed={view === 'race'} onClick={() => setView('race')}>
          <Flag />
          Race
        </button>
      </div>
      <button
        className="square"
        title={expanded ? 'Exit fullscreen' : 'Expand view'}
        onClick={() => setExpanded(!expanded)}
      >
        {expanded ? <Minimize /> : <Maximize />}
      </button>
    </div>
  )
}
function Canvas({
  seek,
  system,
  setSystem,
  choosePrompt,
  changeClue,
  map,
  view,
  setView,
  lesson,
  run,
  jump,
  update,
  pause,
  playing,
  expanded,
  setExpanded,
}: {
  map: MapProps
  view: View
  seek: (step: number) => void
  system: boolean
  setSystem: (v: boolean) => void
  choosePrompt: () => void
  changeClue: (lesson: number) => void
  setView: (v: View) => void
  lesson: number
  run: Run
  jump: (layer: number) => void
  update: Update
  pause: () => void
  playing: boolean
  expanded: boolean
  setExpanded: (b: boolean) => void
}) {
  const [zoom, setZoom] = useState(100)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null)
  function scale(z: number) {
    setZoom(z)
    if (z <= 100) setPan({ x: 0, y: 0 })
  }
  return (
    <main className="canvas">
      <Toolbar view={view} setView={setView} expanded={expanded} setExpanded={setExpanded} />
      {view === 'hardware' ? (
        <Hardware
          s={map.s}
          update={update}
          run={run}
          frame={map.frame}
          jump={jump}
          pause={pause}
          playing={playing}
        />
      ) : view === 'flow' ? (
        <>
          <div className="flow-toggle">
            <button aria-pressed={!system} onClick={() => setSystem(false)}>
              Token journey
            </button>
            <button aria-pressed={system} onClick={() => setSystem(true)}>
              System
            </button>
          </div>
          {system ? (
            <Flow map={map} lesson={lesson} run={run} jump={jump} />
          ) : (
            <Journey
              s={map.s}
              frame={map.frame}
              run={run}
              lesson={lesson}
              seek={seek}
              jump={jump}
              choosePrompt={choosePrompt}
              changeClue={changeClue}
              pause={pause}
            />
          )}
        </>
      ) : view === 'memory' ? (
        <MemoryMap {...map} />
      ) : (
        <>
          <div
            className={'viewport' + (zoom > 100 ? ' draggable' : '')}
            onPointerDown={(e) => {
              drag.current = null
              if (zoom > 100) drag.current = { x: e.clientX - pan.x, y: e.clientY - pan.y, moved: false }
            }}
            onPointerMove={(e) => {
              const start = drag.current
              if (!start || !e.buttons) return
              const x = e.clientX - start.x,
                y = e.clientY - start.y
              if (!start.moved && Math.hypot(x - pan.x, y - pan.y) < 4) return
              start.moved = true
              e.currentTarget.setPointerCapture(e.pointerId)
              const bound = (n: number, v: number) => Math.max(-v, Math.min(n, v))
              setPan({
                x: bound(x, (e.currentTarget.clientWidth * (zoom - 90)) / 200),
                y: bound(y, (e.currentTarget.clientHeight * (zoom - 90)) / 200),
              })
            }}
            onClickCapture={(e) => {
              if (drag.current?.moved) e.stopPropagation()
              drag.current = null
            }}
          >
            <div
              className="scene"
              style={{ transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom / 100})` }}
            >
              <ModelMap {...map} />
            </div>
          </div>
          {map.frame?.drafts && (
            <div className="draft-overlay" aria-live="polite">
              <span>{map.frame.action}</span>
              <Drafts frame={map.frame} slots={map.s.draft} />
            </div>
          )}
          <div className="zoom">
            <button aria-label="Zoom out" disabled={zoom <= 60} onClick={() => scale(zoom - 20)}>
              <Minus />
            </button>
            <span>{zoom}%</span>
            <button aria-label="Zoom in" disabled={zoom >= 240} onClick={() => scale(zoom + 20)}>
              <Plus />
            </button>
            <button aria-label="Fit model" onClick={() => scale(100)}>
              <Scan />
            </button>
          </div>
        </>
      )}
    </main>
  )
}

const attentionStart = trace(initial, bankLesson).frames.findIndex((f) => f.stage === 'read') + 1
function App() {
  const [topic, setTopic] = useState(explorerTopic)
  function closeExplorer() {
    history.replaceState(null, '', location.pathname + location.search)
    setTopic(undefined)
  }
  const exploreButton = (
    <button
      className="explore-link"
      onClick={() => (location.hash = 'explore/attention')}
      aria-label="Architecture explorer"
    >
      <Compass />
      <span>Explorer</span>
    </button>
  )
  useEffect(() => {
    function sync() {
      setTopic(explorerTopic())
      if (location.hash === '#race') setView('race')
      if (location.hash === '#flow') setView('flow')
      if (location.hash === '#attention') {
        setView('flow')
        setSystem(false)
        setLesson(bankLesson)
        seek(attentionStart)
      }
      setPlaying(false)
      setPanel('')
      setMobile('')
      setExpanded(false)
    }
    window.addEventListener('hashchange', sync)
    return () => window.removeEventListener('hashchange', sync)
  }, [])

  const [s, setSettings] = useState(() => {
    const query = new URLSearchParams(location.search)
    const file = checkpoints.find((c) => c.name === query.get('variant'))
    const gpu = devices.findIndex((d) => d.name === query.get('hardware'))
    const base = file
      ? preset(
          initial,
          models.findIndex((m) => m.hybrid),
        )
      : initial
    return configure(base, { variant: file?.name ?? '', gpu: gpu < 0 ? initial.gpu : gpu })
  })
  const [part, setPart] = useState<Part>(s.variant ? 'memory' : 'experts')
  const [manualPart, setManualPart] = useState<Part>()
  const [view, setView] = useState<View>(
    location.hash === '#race'
      ? 'race'
      : ['#flow', '#attention'].includes(location.hash)
        ? 'flow'
        : s.variant
          ? 'memory'
          : 'model',
  )
  const [opponent, setOpponent] = useState<Settings | null>(null)
  const opponentSettings = useMemo(() => opponent ?? challenger(s), [opponent, s])
  useEffect(() => {
    if (view === 'race' && !opponent) setOpponent(opponentSettings)
  }, [view, opponent, opponentSettings])
  const [expanded, setExpanded] = useState(false)
  const [layer, setLayer] = useState(1)
  const [hoverExpert, onHoverExpert] = useState<number>()
  const [system, setSystem] = useState(false)
  const [lesson, setLesson] = useState(bankLesson)
  const [step, setStep] = useState(location.hash === '#attention' ? attentionStart : 0)
  useEffect(() => {
    if (topic) return
    if (
      location.hash === '#attention' &&
      (view !== 'flow' || step !== attentionStart || lesson !== bankLesson || system)
    )
      history.replaceState(null, '', location.pathname + location.search)
    if (['', '#flow', '#race'].includes(location.hash)) {
      const hash = view === 'race' ? '#race' : view === 'flow' ? '#flow' : ''
      if (location.hash !== hash) history.replaceState(null, '', location.pathname + location.search + hash)
    }
  }, [topic, view, step, lesson, system])

  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [panel, setPanel] = useState('')
  const [mobile, setMobile] = useState('')
  useEffect(() => {
    const query = window.matchMedia('(max-width:960px)')
    const resetMobile = () => setMobile('')
    query.addEventListener('change', resetMobile)
    return () => query.removeEventListener('change', resetMobile)
  }, [])
  const run = useMemo(() => trace(s, lesson), [s, lesson])
  const max = run.frames.length
  const frame = run.frames[step - 1]
  const complete = step === max
  useEffect(() => {
    if (!playing || view === 'race') return
    if (complete) {
      setPlaying(false)
      return
    }
    const normal = frame?.duration ?? 800
    const journey = view === 'flow' && !system
    const duration =
      journey && frame && frame.stage !== 'sweep' ? Math.max(normal, frame.pass === 0 ? 2400 : 1400) : normal
    const timer = setTimeout(() => setStep((n) => n + 1), duration / speed)
    return () => clearTimeout(timer)
  }, [frame, playing, speed, complete, view, system])
  useEffect(() => {
    function escape(e: KeyboardEvent) {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) {
        if (explorerTopic()) closeExplorer()
        setExpanded(false)
        setMobile('')
      }
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [])
  const inspected = manualPart ?? frame?.part ?? (view === 'flow' && !system ? 'embedding' : part)
  function seek(position: number) {
    setManualPart(undefined)
    setPlaying(false)
    setStep(position)
  }
  function changeView(next: View) {
    if (view === 'race' || next === 'race') setPlaying(false)
    setView(next)
  }
  function toggle() {
    if (view === 'race') {
      setPlaying(!playing)
      return
    }
    setManualPart(undefined)
    if (!playing && (step === 0 || complete) && view !== 'hardware') setView('flow')
    if (!playing && (step === 0 || complete)) setStep(1)
    setPlaying(!playing)
  }
  const update: Update = (change, id) => {
    const next = configure(s, change)
    onHoverExpert(undefined)
    setSettings(next)
    if (frame && view === 'flow' && !system) {
      const frames = trace(next, lesson).frames
      const match = frames.findIndex(
        (f) =>
          f.pass === frame.pass &&
          f.stage === frame.stage &&
          (f.stage !== 'sweep' || f.layer === Math.min(frame.layer, next.layers)),
      )
      seek(match + 1)
    } else seek(0)
    setPart(id)
    setLayer(change.model !== undefined ? 1 : Math.min(layer, next.layers))
    if (view === 'race' || view === 'hardware' || (view === 'flow' && !system)) return
    if (view === 'memory' && next.model === s.model && change.model === undefined) return
    if (id === 'memory' || id === 'activation' || id === 'runtime') setView('memory')
    else if (view !== 'flow') setView('model')
  }
  function reset() {
    setOpponent(null)
    update(initial, 'experts')
    seek(0)
    setLayer(1)
    setLesson(bankLesson)
    setSpeed(1)
    setView('model')
  }
  function select(id: Part) {
    setPlaying(false)
    if (frame) setManualPart(id)
    else setPart(id)
  }
  function showPanel(name: string) {
    setPlaying(false)
    setPanel(name)
  }
  const map = {
    s,
    frame,
    layer: frame?.layer ?? layer,
    hoverExpert,
    onHoverExpert,
    part: inspected,
    select: (id: Part) => {
      select(id)
      if (expanded) setExpanded(false)
      if (innerWidth <= 960) setMobile('inspect')
    },
  }
  function jump(n: number) {
    const index = run.frames.findIndex(
      (f) =>
        f.pass === (frame?.pass ?? 0) &&
        f.layer === n &&
        (n === 1 ? f.stage === (s.experts ? 'route' : 'compute') : f.stage === 'sweep'),
    )
    if (index >= 0) seek(index + 1)
  }
  function changeLayer(n: number) {
    if (!frame) {
      setLayer(n)
      return
    }
    jump(n)
    setManualPart(inspected)
  }
  if (topic)
    return (
      <Explorer
        topic={topic}
        s={s}
        close={closeExplorer}
        update={(change, id) => {
          update(change, id)
          seek(0)
          setView(id === 'memory' ? 'memory' : 'model')
          closeExplorer()
        }}
      />
    )
  const playIcon = playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />
  return (
    <div className={'app' + (expanded ? ' expanded' : '')} data-playing={playing}>
      <header>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          LayerLab
        </div>
        <span className="subtitle">LLM Simulator</span>
        <nav>
          <DetailSelect />
          {exploreButton}
          <button className="guide-link" onClick={() => showPanel('guide')} aria-label="Guide">
            <BookOpen />
            <span>Guide</span>
          </button>
          <button className="compare-link" onClick={() => showPanel('compare')} aria-label="Compare">
            <Columns2 />
            <span>Compare</span>
          </button>
          <button
            className="primary"
            onClick={toggle}
            disabled={view === 'race' && (measure(s).exceeds || measure(opponentSettings).exceeds)}
          >
            {playIcon}
            {playing ? 'Pause' : view === 'race' ? 'Run race' : complete ? 'Replay' : 'Run inference'}
          </button>
        </nav>
      </header>
      <div className="mobile-bar">
        <DetailSelect />
        <button onClick={() => setMobile('parameters')}>
          <SlidersHorizontal />
          {view === 'race' ? 'Setup A' : 'Parameters'}
        </button>
        {exploreButton}
        <button onClick={() => setMobile('inspect')}>
          <ScanSearch />
          {view === 'race' ? 'Setup B' : 'Inspector'}
        </button>
      </div>
      {view === 'race' ? (
        <Race
          a={s}
          b={opponentSettings}
          update={update}
          setB={setOpponent}
          lesson={lesson}
          playing={playing}
          setPlaying={setPlaying}
          toolbar={<Toolbar view={view} setView={changeView} expanded={expanded} setExpanded={setExpanded} />}
          mobile={mobile}
          setMobile={setMobile}
          prompt={() => showPanel('prompt')}
          edit={(i) => {
            setPlaying(false)
            setExpanded(false)
            if (innerWidth <= 960) setMobile(i ? 'inspect' : 'parameters')
            else
              requestAnimationFrame(() =>
                document
                  .querySelector<HTMLSelectElement>(
                    '.race-side.' + (i ? 'right' : 'left') + ' select[aria-label="Hardware preset"]',
                  )
                  ?.focus(),
              )
          }}
        />
      ) : (
        <>
          <div className="workspace">
            {mobile && <button aria-label="Close panel" className="scrim" onClick={() => setMobile('')} />}
            <aside className={'left ' + (mobile === 'parameters' ? 'open' : '')}>
              <button
                className="mobile-close icon"
                aria-label="Close parameters"
                onClick={() => setMobile('')}
              >
                <X />
              </button>
              <Parameters lesson={lesson} s={s} update={update} reset={reset} />
            </aside>
            <Canvas
              seek={seek}
              system={system}
              setSystem={setSystem}
              choosePrompt={() => showPanel('prompt')}
              changeClue={(i) => {
                setLesson(i)
                seek(attentionStart)
              }}
              map={map}
              view={view}
              setView={changeView}
              lesson={lesson}
              run={run}
              jump={jump}
              update={update}
              playing={playing}
              pause={() => setPlaying(false)}
              expanded={expanded}
              setExpanded={setExpanded}
            />
            <aside className={'right ' + (mobile === 'inspect' ? 'open' : '')}>
              <button
                className="mobile-close icon"
                aria-label="Close inspector"
                onClick={() => setMobile('')}
              >
                <X />
              </button>
              <GpuStats s={s} update={update} select={select} />
              <Inspector {...map} lesson={lesson} setLayer={changeLayer} pause={() => setPlaying(false)} />
            </aside>
          </div>
          <footer>
            <input
              className="timeline"
              aria-label="Inference timeline"
              type="range"
              min={0}
              max={max}
              value={step}
              style={{ backgroundSize: (step / max) * 100 + '% 4px, 100% 4px' }}
              onChange={(e) => seek(+e.target.value)}
            />
            <div className="transport">
              <button aria-label="Restart" disabled={!step} onClick={() => seek(0)}>
                <RotateCcw />
              </button>
              <button aria-label="Step back" disabled={!step} onClick={() => seek(step - 1)}>
                <StepBack fill="currentColor" />
              </button>
              <button className="play" aria-label={playing ? 'Pause playback' : 'Play'} onClick={toggle}>
                {playIcon}
              </button>
              <button aria-label="Step forward" disabled={complete} onClick={() => seek(step + 1)}>
                <StepForward fill="currentColor" />
              </button>
              <div className="speed">
                <select aria-label="Speed" value={speed} onChange={(e) => setSpeed(+e.target.value)}>
                  {[0.5, 1, 2, 4].map((v) => (
                    <option key={v} value={v}>
                      {v}×
                    </option>
                  ))}
                </select>
                <ChevronDown />
              </div>
            </div>
            <div className="tokens">
              <button className="prompt" onClick={() => showPanel('prompt')}>
                Prompt
                <Pencil />
              </button>
              <div
                className="stream"
                ref={(el) => {
                  if (el) el.scrollLeft = frame?.offset ? el.scrollWidth : 0
                }}
              >
                {run.prompt.map((t, i) => (
                  <span key={i}>{t}</span>
                ))}
                <ArrowRight />
                {run.words.slice(0, frame?.offset ?? 0).map((t, i) => (
                  <span className="generated" key={i}>
                    {t}
                  </span>
                ))}
                {!frame?.offset && <span className="empty-token">···</span>}
              </div>
            </div>
            <div className="status" aria-live="polite">
              <b>{complete ? 'Complete' : (frame?.action ?? 'Ready')}</b>
              <span>
                Step {step} / {max}
              </span>
            </div>
            <Credit />
          </footer>
        </>
      )}
      {panel === 'guide' && <Guide close={() => setPanel('')} />}
      {panel === 'compare' && (
        <Comparison
          s={s}
          lesson={lesson}
          close={() => setPanel('')}
          apply={(settings) => {
            update(settings, 'experts')
            seek(0)
            setView(settings.variant ? 'memory' : 'model')
            setPanel('')
          }}
        />
      )}
      {panel === 'prompt' && (
        <Dialog title="Choose a sample prompt" close={() => setPanel('')}>
          <div className="lessons">
            {lessons.map((l, i) => (
              <button
                key={i}
                aria-pressed={lesson === i}
                onClick={() => {
                  setLesson(i)
                  seek(0)
                  setPanel('')
                  setPart('embedding')
                }}
              >
                {l.prompt}
                {i === lesson && <Check />}
              </button>
            ))}
          </div>
        </Dialog>
      )}
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <DetailProvider>
    <App />
    {location.hostname === 'layer-lab.manojvivek.dev' && <Analytics />}
  </DetailProvider>,
)
