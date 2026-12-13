import { useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  ChevronDown,
  Copy,
  Flag,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  StepBack,
  StepForward,
  Trophy,
  X,
} from 'lucide-react'
import { Parameters, type Update } from './Controls'
import { Credit } from './Credit'
import { useLevel } from './Detail'
import { piece } from './journey'
import { milliseconds as ms } from './performance'
import { configure, formatName, indices, lessons, size, type Settings } from './simulation'
import { racePlan, snapshot, resources, type Plan, type Snapshot, type Resource } from './raceTiming'
import './race.css'

const colors: Record<Resource, string> = {
  GPU: '#917aea',
  CPU: '#5696d9',
  Experts: '#fa843f',
  Handoffs: '#32aa92',
  SSD: '#d8669a',
}
const names: Record<Resource, string> = {
  GPU: 'GPU work',
  CPU: 'CPU layers',
  Experts: 'Expert copies',
  Handoffs: 'Device transfers',
  SSD: 'Disk reads',
}

function TimingStrip({
  plan,
  state,
  max,
  seek,
}: {
  plan: Plan
  state: Snapshot
  max: number
  seek?: (token: number) => void
}) {
  const path = useMemo(() => {
    const lines: Record<Resource, string> = { GPU: '', CPU: '', Experts: '', Handoffs: '', SSD: '' }
    for (const x of plan.intervals)
      lines[x.resource] +=
        'M' + ((1000 * x.start) / max).toFixed(3) + ' 0H' + ((1000 * x.end) / max).toFixed(3)
    return (
      <svg viewBox="0 0 1000 10" preserveAspectRatio="none" aria-hidden="true">
        {resources.map((k) => (
          <path key={k} d={lines[k]} stroke={colors[k]} strokeWidth="20" />
        ))}
      </svg>
    )
  }, [plan, max])
  return (
    <div className="race-strip">
      {path}
      <i style={{ left: (100 * state.time) / max + '%' }} />
      {plan.arrivals.map((t, i) =>
        t === plan.arrivals[i + 1] ? null : (
          <button
            key={i}
            style={{ left: (100 * t) / max + '%' }}
            disabled={!seek}
            onClick={() => seek?.(i + 1)}
            aria-label={'Jump to token ' + (i + 1) + ' at ' + ms(t)}
            title={'Through token ' + (i + 1) + ' · ' + ms(t)}
          />
        ),
      )}
    </div>
  )
}

function Lane({
  plan,
  state,
  letter,
  winner,
  max,
  seek,
  edit,
}: {
  plan: Plan
  state: Snapshot
  letter: string
  winner: boolean
  max: number
  seek?: (token: number) => void
  edit: () => void
}) {
  const level = useLevel()
  const { s, report, run, arrivals } = plan
  const { layout } = report
  const { device, exceeds, largest } = layout
  const { time, current, count, done } = state
  const progress = current ? current.layer - 1 : s.layers
  const fetching = !!time && (current?.resource === 'Experts' || current?.resource === 'SSD')
  const resource = current?.resource
  const failed = exceeds
  return (
    <article className="race-lane" data-winner={winner} aria-label={'Setup ' + letter}>
      <div className="race-line">
        <button className="race-id" onClick={edit} title={'Edit setup ' + letter}>
          <b>{letter}</b>
          {s.cards > 1 ? s.cards + ' × ' : ''}
          {device.name}
          <Pencil size={13} />
        </button>
        <strong>
          {winner && <i className="race-flag" aria-hidden="true" />}
          {failed ? 'Over capacity' : done ? 'Finished' : !time ? 'Ready' : (current?.phase ?? 'Verified')}
        </strong>
      </div>
      <small>
        {layout.m.name} · {formatName(s)} · {layout.used.toFixed(1)} / {layout.totalMemory} GiB
      </small>
      {failed ? (
        <div className="race-error">
          <b>
            Needs {size(largest.peak - device.memory)} more on{' '}
            {layout.unified ? 'the shared pool' : 'GPU ' + (largest.id + 1)}.
          </b>
          <p>
            {layout.unified
              ? 'Use a smaller variant or move the n-gram table to SSD.'
              : 'Reduce the expert cache, move layers to the CPU or choose a larger GPU.'}
          </p>
          <button onClick={edit}>Edit setup {letter}</button>
        </div>
      ) : (
        <>
          <div className="race-output">
            <div className="race-line">
              <b>
                {count} / {run.words.length} tokens
              </b>
              <strong>{ms(time)}</strong>
            </div>
            <div className="race-words">
              {count ? (
                run.words.slice(0, count).map((w, i) => <span key={i}>{piece(w)}</span>)
              ) : (
                <small>{time ? 'Waiting for first token…' : 'Output appears here'}</small>
              )}
            </div>
          </div>
          <div className="race-line race-stage">
            <span>
              <i style={{ background: done ? '#35b795' : colors[resource ?? 'GPU'] }} />
              {done ? 'Complete' : !time ? 'Prompt ready' : (current?.label ?? 'Draft verified')}
            </span>
            <small>
              {done ? s.layers : time ? Math.min(s.layers, progress + 1) : 0} / {s.layers} layers
            </small>
          </div>
          <div className="race-layers" aria-hidden="true">
            {indices(s.layers).map((i) => (
              <i
                key={i}
                style={{
                  background:
                    time && current && i === progress
                      ? '#ff6925'
                      : i < layout.gpuLayers
                        ? colors.GPU
                        : colors.CPU,
                  opacity: i < progress || (time && i === progress) ? 1 : 0.22,
                }}
              />
            ))}
          </div>
          <div className="race-path" data-wait={!!fetching}>
            <b>
              {layout.unified
                ? 'Shared'
                : fetching
                  ? resource === 'SSD'
                    ? 'SSD'
                    : 'RAM'
                  : s.cpu
                    ? 'CPU'
                    : s.backing}
            </b>
            <div>
              <i />
              <span>
                {layout.unified
                  ? 'One pool'
                  : fetching
                    ? resource === 'SSD'
                      ? 'Reading'
                      : 'Copying'
                    : s.cpu
                      ? s.cpu + ' CPU layers'
                      : s.cache < s.experts
                        ? s.cache + ' / ' + s.experts + ' cached'
                        : 'Resident'}
              </span>
            </div>
            <b className={resource === 'GPU' && time ? 'on' : ''}>
              {time && resource === 'SSD' ? 'RAM' : 'GPU'}
            </b>
          </div>
          <div className="race-line race-label">
            <small>Token arrivals</small>
            <small>Finish {ms(report.time)}</small>
          </div>
          <TimingStrip plan={plan} state={state} max={max} seek={seek} />
          <div className="race-metrics">
            <div>
              First token<b>{ms(report.ttft)}</b>
            </div>
            <div>
              {s.batch > 1 ? 'Batch tok/s' : 'Tokens/s'}
              <b>{time ? state.rate.toFixed(1) : '—'}</b>
            </div>
            {level > 0 && (
              <>
                <div>
                  Reads / GPU<b>{time ? state.bandwidth.toFixed(0) + ' GB/s' : '—'}</b>
                </div>
                <div>
                  GPU compute<b>{time ? state.utilization.toFixed(1) + '%' : '—'}</b>
                </div>
              </>
            )}
          </div>
          <div className="race-limit">
            {level === 0 ? 'Most time goes to ' : 'Limit · '}
            {report.bound}
          </div>
          {level >= 2 && (
            <div className="race-detail">
              {report.costs
                .filter((c) => c.ms > 0)
                .map((c) => (
                  <div className="race-line" key={c.name}>
                    <small>{names[c.name as Resource]}</small>
                    <small>
                      {ms(state.costs[c.name as Resource])} / {ms(c.ms)}
                    </small>
                  </div>
                ))}
              {level === 3 && (
                <small>
                  {s.batch} × {s.context} slots · {s.prefix} prior tokens · {report.passes.length} passes ·{' '}
                  {device.bandwidth} GB/s peak
                </small>
              )}
            </div>
          )}
          {level >= 2 && arrivals.some((t, i) => arrivals[i - 1] === t) && (
            <small>Matching drafts can arrive together.</small>
          )}
        </>
      )}
    </article>
  )
}

const tieMargin = 0.0001 // milliseconds

function explain(plans: Plan[], states: Snapshot[], token: boolean, clock: number) {
  const [a, b] = states
  if (plans.some((p) => p.report.layout.exceeds))
    return 'Both setups need to fit in memory before the race can start.'
  if (!a.time && !b.time)
    return 'Start the race or drag the clock. Each white tick marks a token arrival. Select a tick to stop there.'
  const leader = a.count === b.count ? (a.time <= b.time ? 0 : 1) : a.count > b.count ? 0 : 1
  const slow = 1 - leader
  const letter = leader ? 'B' : 'A',
    other = leader ? 'A' : 'B'
  const gap = Math.abs(a.time - b.time)
  const lead =
    token && !Number.isInteger(clock)
      ? 'Both are working toward token ' + (a.count + 1) + '.'
      : token || (a.done && b.done)
        ? gap < tieMargin
          ? 'Both took the same time.'
          : letter +
            ' took ' +
            ms(gap) +
            ' less to reach ' +
            (token ? 'token ' + a.count : 'the finish') +
            '.'
        : a.count === b.count
          ? 'Both have produced ' + a.count + ' tokens.'
          : letter +
            ' leads by ' +
            Math.abs(a.count - b.count) +
            ' token' +
            (Math.abs(a.count - b.count) === 1 ? '' : 's') +
            '.'
  const lag = states[slow],
    setup = plans[slow]
  const wait = lag.costs.Experts + lag.costs.SSD
  if (a.done && b.done && gap < tieMargin) return lead
  if (!lag.done && lag.current?.phase.startsWith('Reasoning'))
    return lead + ' ' + other + ' is spending a pass on hidden reasoning.'
  if (!lag.done && lag.current?.phase.startsWith('Verify'))
    return lead + ' ' + other + ' is verifying proposed tokens.'
  if (wait > states[leader].costs.Experts + states[leader].costs.SSD + 0.001)
    return (
      lead +
      ' ' +
      other +
      ' has spent ' +
      ms(wait) +
      ' waiting for ' +
      (lag.costs.SSD ? 'disk reads and transfers.' : 'expert weights to cross PCIe.')
    )
  if (lag.costs.CPU > states[leader].costs.CPU + 0.001)
    return (
      lead +
      ' ' +
      other +
      ' has spent ' +
      ms(lag.costs.CPU) +
      ' running ' +
      setup.s.cpu +
      ' layers on the CPU.'
    )
  if (a.count === b.count && gap < tieMargin)
    return (
      lead +
      ' ' +
      (a.current?.label === b.current?.label
        ? 'Both are at the same stage.'
        : 'Check the highlighted layers to see their progress.')
    )
  return lead + ' ' + other + ' spends most of its time on ' + setup.report.bound.toLowerCase() + '.'
}

type Props = {
  a: Settings
  b: Settings
  update: Update
  setB: (s: Settings) => void
  lesson: number
  playing: boolean
  setPlaying: (v: boolean) => void
  toolbar: ReactNode
  mobile: string
  setMobile: (s: string) => void
  prompt: () => void
  edit: (i: number) => void
}
export function Race({
  a,
  b,
  update,
  setB,
  lesson,
  playing,
  setPlaying,
  toolbar,
  mobile,
  setMobile,
  prompt,
  edit,
}: Props) {
  const [token, setToken] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [clock, setClock] = useState(0)
  const plans = useMemo(
    () => [racePlan(a, lesson), racePlan({ ...b, limit: a.limit }, lesson)],
    [a, b, lesson],
  )
  const maxTime = Math.max(...plans.map((p) => p.report.time))
  const max = token ? a.limit : maxTime
  const invalid = plans.some((p) => p.report.layout.exceeds)
  const states = plans.map((p) => snapshot(p, Math.min(max, clock), token))
  const complete = clock >= max
  const [timeA, timeB] = plans.map((p) => p.report.time)
  const winner = complete && !invalid && Math.abs(timeA - timeB) >= tieMargin ? (timeA < timeB ? 0 : 1) : null
  const speedup = maxTime / Math.min(timeA, timeB)
  useEffect(() => {
    setClock(0)
    setPlaying(false)
  }, [plans, setPlaying])
  useEffect(() => {
    if (!playing) return
    if (invalid) {
      setPlaying(false)
      return
    }
    let id = 0,
      last = performance.now(),
      position = clock >= max ? 0 : clock
    const animate = (now: number) => {
      position = Math.min(max, position + (Math.max(0, Math.min(100, now - last)) * speed * max) / 12000)
      last = now
      setClock(position)
      if (position >= max) setPlaying(false)
      else id = requestAnimationFrame(animate)
    }
    id = requestAnimationFrame(animate)
    return () => cancelAnimationFrame(id)
  }, [playing, speed, max, invalid, setPlaying])
  function seek(n: number) {
    setPlaying(false)
    setClock(Math.max(0, Math.min(max, n)))
  }
  const points = token
    ? indices(a.limit).map((i) => i + 1)
    : plans.flatMap((p) => p.arrivals).sort((x, y) => x - y)
  function changeMode(next: boolean) {
    if (token === next) return
    setPlaying(false)
    setClock(next ? Math.min(...states.map((s) => s.count)) : Math.max(...states.map((s) => s.time)))
    setToken(next)
  }
  const updateB: Update = (change, id) => {
    setPlaying(false)
    if (change.limit !== undefined && change.limit !== a.limit) update({ limit: change.limit }, id)
    setB(configure(plans[1].s, change))
  }
  const side = (i: number) => {
    const letter = i ? 'B' : 'A'
    const open = mobile === (i ? 'inspect' : 'parameters')
    return (
      <aside className={(i ? 'right' : 'left') + ' race-side' + (open ? ' open' : '')}>
        <button
          className="mobile-close icon"
          aria-label={'Close setup ' + letter}
          onClick={() => setMobile('')}
        >
          <X />
        </button>
        <div className="race-line">
          <h2>Setup {letter}</h2>
          <button
            title={'Copy setup ' + (i ? 'A to B' : 'B to A')}
            onClick={() => (i ? updateB(a, 'memory') : update(plans[1].s, 'memory'))}
          >
            <Copy size={14} />
            Copy {i ? 'A' : 'B'}
          </button>
        </div>
        <Parameters compact lesson={lesson} s={plans[i].s} update={i ? updateB : update} />
      </aside>
    )
  }
  return (
    <>
      <div className="workspace race-workspace">
        {mobile && <button aria-label="Close panel" className="scrim" onClick={() => setMobile('')} />}
        {side(0)}
        <main className="canvas">
          {toolbar}
          <div className="race-scroll">
            <div className="race-content">
              <div className="race-line race-intro">
                <h2>
                  <Flag /> Inference race
                </h2>
                <div className="segments" role="group" aria-label="Synchronize race">
                  <button aria-pressed={!token} onClick={() => changeMode(false)}>
                    By time
                  </button>
                  <button aria-pressed={token} onClick={() => changeMode(true)}>
                    By token
                  </button>
                </div>
              </div>
              <button className="race-prompt" onClick={prompt}>
                <small>Prompt</small>
                {lessons[lesson].prompt}
                <Pencil size={14} />
              </button>
              <div className="race-reason">
                <div role="status">
                  {winner !== null && (
                    <span className="race-badge">
                      <Trophy aria-hidden="true" />
                      Setup {winner === 0 ? 'A' : 'B'} wins
                      {speedup >= 1.01 && ' · ' + speedup.toFixed(speedup < 1.05 ? 2 : 1) + '× faster'}
                    </span>
                  )}
                  {complete && !invalid && winner === null && <b>Tie</b>}
                </div>
                <span>{explain(plans, states, token, clock)}</span>
              </div>
              <div className="race-pair">
                {plans.map((plan, i) => (
                  <Lane
                    key={i}
                    plan={plan}
                    state={states[i]}
                    letter={i ? 'B' : 'A'}
                    winner={winner === i}
                    max={maxTime}
                    seek={invalid ? undefined : (n) => seek(token ? n : plan.arrivals[n - 1])}
                    edit={() => edit(i)}
                  />
                ))}
              </div>
              <div className="race-key">
                {resources
                  .filter((k) => plans.some((p) => p.report.costs.some((c) => c.name === k && c.ms > 0)))
                  .map((k) => (
                    <span key={k}>
                      <i style={{ background: colors[k] }} />
                      {names[k]}
                    </span>
                  ))}
              </div>
              <small className="race-note">
                Simulated warm run ·{' '}
                {token ? 'Same token number, independent clocks.' : 'One clock for both setups.'} Rates and
                GPU use are averages so far. First token and finish are estimates.
              </small>
            </div>
          </div>
        </main>
        {side(1)}
      </div>
      <footer className="race-footer">
        <input
          className="timeline"
          type="range"
          aria-label="Race timeline"
          aria-valuetext={token ? 'Token ' + Math.floor(clock) : ms(clock)}
          min={0}
          max={max}
          step={token ? 1 : 'any'}
          value={clock}
          disabled={invalid}
          style={{ backgroundSize: (100 * clock) / max + '% 4px,100% 4px' }}
          onChange={(e) => seek(+e.target.value)}
        />
        <div className="transport">
          <button aria-label="Restart race" onClick={() => seek(0)} disabled={!clock}>
            <RotateCcw />
          </button>
          <button
            aria-label="Previous token"
            disabled={!clock}
            onClick={() => seek(points.filter((p) => p < clock - 0.000001).at(-1) ?? 0)}
          >
            <StepBack />
          </button>
          <button
            className="play"
            aria-label={playing ? 'Pause race' : 'Play race'}
            disabled={invalid}
            onClick={() => setPlaying(!playing)}
          >
            {playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
          </button>
          <button
            aria-label="Next token"
            disabled={complete || invalid}
            onClick={() => seek(points.find((p) => p > clock + 0.000001) ?? max)}
          >
            <StepForward />
          </button>
          <div className="speed">
            <select aria-label="Race speed" value={speed} onChange={(e) => setSpeed(+e.target.value)}>
              {[0.25, 0.5, 1, 2, 4].map((v) => (
                <option value={v} key={v}>
                  {v}×
                </option>
              ))}
            </select>
            <ChevronDown />
          </div>
        </div>
        <div className="race-summary">
          {invalid
            ? 'Adjust memory to run'
            : complete
              ? 'Race complete'
              : token
                ? 'Matching output tokens'
                : 'Shared clock'}{' '}
          · Simulated playback
        </div>
        <div className="status">
          <b>{invalid ? 'Paused' : token ? 'Token ' + Math.floor(clock) : ms(clock)}</b>
          <span>of {token ? a.limit : ms(maxTime)}</span>
        </div>
        <Credit />
      </footer>
    </>
  )
}
