import { useLevel } from './Detail'
import { useState, useEffect, useMemo } from 'react'
import { ArrowRight, CircleHelp, Download, Settings2, TriangleAlert } from 'lucide-react'
import { Cards, Dialog, MachineSettings, Slider, type ControlsProps } from './Controls'
import { indices, layerDevice, size, type Run, type Frame } from './simulation'
import { estimate, milliseconds } from './performance'
import './hardware.css'

type Report = ReturnType<typeof estimate>

function Board({ type }: { type: 'ssd' | 'ram' | 'cpu' | 'gpu' }) {
  const chip = type === 'cpu' || type === 'gpu'
  const fill = { ssd: '#b9d9fc', ram: '#91e0cb', cpu: '#ffc391', gpu: '#bfb1ff' }[type]
  return (
    <svg
      className={'board board-' + type}
      viewBox="0 0 100 72"
      fill="none"
      stroke="#373846"
      strokeLinejoin="round"
      strokeWidth="1.4"
      aria-hidden
    >
      {chip ? (
        <g>
          {[0, 90, 180, 270].map((a) => (
            <g key={a} transform={`rotate(${a} 50 36)`}>
              {indices(9).map((i) => (
                <path key={i} d={`M${30 + 5 * i} 1v9`} />
              ))}
            </g>
          ))}
          <rect x="21" y="7" width="58" height="58" rx="6" fill={fill} />
          <rect x="27" y="13" width="46" height="46" rx="4" fill="#fff" fillOpacity=".5" />
          {indices(16).map((i) => (
            <rect
              key={i}
              className="core"
              style={{ animationDelay: -i * 0.135 + 's' }}
              x={31 + (i % 4) * 10}
              y={17 + Math.floor(i / 4) * 10}
              width="8"
              height="8"
              rx="1"
              fill={fill}
              strokeWidth=".8"
            />
          ))}
        </g>
      ) : (
        <g>
          {[0, 1].map((n) => (
            <g key={n} transform={`translate(${n * 4} ${n * 25})`}>
              <rect x="2" y="7" width="92" height="30" rx="3" fill={fill} />
              {indices(11).map((i) => (
                <path key={i} d={`M${8 + i * 7} 32v5h4v-5Z`} fill="#ffde86" strokeWidth=".8" />
              ))}
              {indices(type === 'ssd' ? 3 : 6).map((i) => (
                <rect
                  key={i}
                  x={7 + i * (type === 'ssd' ? 24 : 13)}
                  y="12"
                  width={type === 'ssd' ? 21 : 10}
                  height="15"
                  rx="1.5"
                  fill="#49485b"
                />
              ))}
              <circle cx="87" cy="18" r="2.6" fill="white" />
            </g>
          ))}
        </g>
      )}
    </svg>
  )
}

function Metrics({ report, details }: { report: Report; details: () => void }) {
  const level = useLevel()
  const { layout, ttft, rate, bound, time, costs, loadMs } = report
  return (
    <div className="estimates">
      <div className="row">
        <h3>Performance estimate</h3>
        <button onClick={details}>
          How it works <CircleHelp />
        </button>
      </div>
      <div className="readouts">
        <div>
          Model load<b>{milliseconds(loadMs)}</b>
        </div>
        <div>
          First token<b>{layout.exceeds ? '—' : milliseconds(ttft)}</b>
        </div>
        <div>
          Tokens / sec<b>{layout.exceeds ? '—' : rate.toFixed(1)}</b>
        </div>
        <div>
          {layout.unified ? 'Shared peak' : 'Peak / GPU'}
          <b>{size(layout.largest.peak)}</b>
        </div>
      </div>
      {layout.exceeds ? (
        <div className="warning">
          <TriangleAlert />
          {layout.unified ? 'Shared pool' : 'GPU ' + (layout.largest.id + 1)} needs{' '}
          {size(layout.largest.peak - layout.device.memory)} more.{' '}
          {layout.unified ? 'Try a smaller variant.' : 'Increase GPU count or offload layers.'}
        </div>
      ) : (
        <>
          <div className="row limit">
            <span>Time by component</span>
            <strong>Limit · {bound}</strong>
          </div>
          <div className="costs">
            {costs.map((cost) => (
              <div
                key={cost.name}
                title={cost.name + ' · ' + milliseconds(cost.ms)}
                style={{
                  width: (cost.ms * 100) / time + '%',
                  background: cost.color,
                  minWidth: cost.ms ? 2 : 0,
                }}
              />
            ))}
          </div>
          {level > 0 && (
            <div className="cost-key">
              {costs.map((cost) => (
                <span key={cost.name}>
                  <i style={{ background: cost.color }} />
                  {cost.name} {milliseconds(cost.ms)}
                  {level >= 2 && ' · ' + ((cost.ms / time) * 100).toFixed(1) + '%'}
                </span>
              ))}
            </div>
          )}
          {level === 3 && (
            <small>
              Compute {milliseconds(report.computeMs)} · Reads {milliseconds(report.memoryMs)} · Stages can
              overlap
            </small>
          )}
        </>
      )}
    </div>
  )
}

function Method({ report }: { report: Report }) {
  const { layout, loadMs, diskMs, uploadMs, handoffBytes, crossings, time } = report
  return (
    <div className="guide">
      {layout.unified ? (
        <>
          <h3>One shared memory pool</h3>
          <p>
            Reading the model from SSD takes {milliseconds(diskMs)} at the selected disk speed. Both
            processors access the same weights directly. The simulation places all layers on the GPU and
            reserves the entire pool for this estimate. macOS and other apps need room too.
          </p>
        </>
      ) : (
        <>
          <h3>Cold load</h3>
          <p>
            Resident weights travel from SSD to RAM. GPU weights then cross PCIe. SSD offload streams active
            CPU weights and missing experts through a reusable RAM buffer. Playback stretches these steps for
            visibility.
          </p>
          <code>
            {milliseconds(diskMs)} + {milliseconds(uploadMs)} = {milliseconds(loadMs)}
          </code>
          <h3>Layer placement</h3>
          <p>
            Each GPU takes a consecutive block of layers. GPU 1 holds both the input embedding and output
            head. The CPU executes any final offloaded layers. One stage runs at a time.
          </p>
          <p>
            Each pass has {crossings} device crossings. Each sends {handoffBytes.toLocaleString('en-US')}{' '}
            bytes per position for this batch, plus an assumed 10 µs of latency. The cache stays beside its
            layer.
          </p>
        </>
      )}
      {layout.m.hybrid && (
        <p>
          The Qwen4 n-gram table uses {size(layout.ngram)} {layout.tableRAM ? 'in memory' : 'on SSD'} at the
          selected precision. Every fourth layer uses a token cache. The others update a fixed-size state.
        </p>
      )}
      <h3>Timing model</h3>
      <p>
        The slower of arithmetic and memory reads determines each stage’s time. GPU reads use 70% of{' '}
        {layout.device.bandwidth} GB/s per device. CPU compute uses 1 TFLOP/s. The GPU load indicators average
        across the request and all GPUs.
      </p>
      <p>
        First token includes the prompt and reasoning steps on a warm model. Prior context is cached. Output
        rate divides all visible batch tokens by {milliseconds(time)} including prefill. Sequences share one
        example route. MTP verification adds a grouped forward pass.
      </p>
      <p>
        These teaching estimates omit queueing, network latency, kernel launches, n-gram lookup latency and
        draft-head overhead.
      </p>
      <div className="sources">
        <a
          href="https://docs.nvidia.com/nsight-compute/pdf/ProfilingGuide.pdf#page=58"
          target="_blank"
          rel="noreferrer"
        >
          Roofline model ↗
        </a>
        <a
          href="https://huggingface.co/docs/accelerate/usage_guides/big_modeling"
          target="_blank"
          rel="noreferrer"
        >
          Layer placement ↗
        </a>
      </div>
    </div>
  )
}

export function Hardware({
  s,
  update,
  run,
  frame,
  jump,
  pause,
  playing,
}: ControlsProps & {
  run: Run
  frame?: Frame
  jump: (n: number) => void
  pause: () => void
  playing: boolean
}) {
  const report = useMemo(() => estimate(s, run), [s, run])
  const { layout, computeShare, bandwidthShare, bandwidth, cpuCache, residentRAM } = report
  const { device, shards, weights, host, gpuLayers, exceeds } = layout
  const [dialog, setDialog] = useState('')
  const [load, setLoad] = useState(0)
  useEffect(() => setLoad(0), [run, frame])
  useEffect(() => {
    if (playing) setLoad(0)
  }, [playing])
  useEffect(() => {
    if (!load) return
    const timer = setTimeout(
      () => setLoad(load > (device.unified ? 1 : s.cards + 1) ? 0 : load + 1),
      load === 1 ? 800 + Math.min(2000, report.diskMs / 5) : 1000,
    )
    return () => clearTimeout(timer)
  }, [load, s.cards, report.diskMs, device.unified])
  function open(name: string) {
    pause()
    setDialog(name)
  }
  const active =
    frame?.handoff?.[1] ??
    (frame &&
      (['embed', 'lookup', 'logits', 'sample', 'propose', 'verify', 'resolve', 'reason', 'write'].includes(
        frame.stage,
      )
        ? 'GPU 1'
        : layerDevice(s, frame.layer)))
  const complete = load > (device.unified ? 1 : s.cards + 1)
  const ramUsage =
    load && !complete
      ? residentRAM + shards.filter((card) => load <= card.id + 2).reduce((sum, c) => sum + c.weights, 0)
      : residentRAM + cpuCache
  const diskActive = load
    ? load === 1
    : frame?.stage === 'fetch' ||
      (s.backing === 'SSD' &&
        frame?.stage === 'sweep' &&
        (frame.layer > gpuLayers || !!frame.routes[frame.layer - 1].misses.length))
  const toCPU = frame?.handoff?.[1] === 'CPU'
  const toHead = frame?.handoff?.[1] === 'GPU 1'
  const backToFirst = toHead && frame?.handoff?.[0] !== 'CPU'
  const busyCPU = active === 'CPU' && !load
  const transferring = load
    ? load > 1 && !complete
    : frame?.stage === 'transfer' ||
      frame?.handoff?.includes('CPU') ||
      (frame?.stage === 'sweep' && !!frame.routes[frame.layer - 1].misses.length)
  const destination = active === 'GPU' ? 'GPU 1' : active
  const caption = load
    ? complete
      ? 'Weights loaded'
      : load === 1
        ? device.unified
          ? 'SSD → Shared memory'
          : 'SSD → RAM'
        : 'RAM → GPU ' + (load - 1)
    : frame
      ? frame.action
      : 'Ready'
  return (
    <div className="hardware">
      <div className="machine">
        <div className="machine-controls">
          {device.unified ? (
            <strong style={{ gridColumn: '1 / 3' }}>M4 Max · 40-core GPU</strong>
          ) : (
            <>
              <Cards s={s} update={update} />
              <Slider
                label="CPU layers"
                min={0}
                max={s.layers - s.cards}
                value={s.cpu}
                onChange={(cpu) => update({ cpu }, 'stack')}
              />
            </>
          )}
          <button className="tune" onClick={() => open('settings')}>
            <Settings2 />
            Configure
          </button>
        </div>
        <div className={load ? 'system loading' : 'system'}>
          {device.unified ? (
            <div className="apple-layout">
              <button className={'host' + (load === 1 ? ' busy' : '')} onClick={() => open('settings')}>
                <Board type="ssd" />
                <span>
                  SSD<small>{size(weights + layout.ngram)} text weights</small>
                </span>
              </button>
              <div className="apple-wire">↓ {s.disk} GB/s</div>
              <div className="shared-chip">
                <div className="apple-cores">
                  <div>
                    <Board type="cpu" />
                    CPU
                  </div>
                  <div className={frame ? 'running' : ''}>
                    <Board type="gpu" />
                    GPU
                  </div>
                </div>
                <div className="apple-fabric">
                  <span>{device.bandwidth} GB/s</span>
                </div>
                <button
                  className="shared-bank"
                  onClick={() => {
                    setLoad(0)
                    jump(1)
                  }}
                >
                  <div className="row">
                    <strong>Unified memory</strong>
                    <span>{size(load === 1 ? 0 : layout.used)} / 64 GiB</span>
                  </div>
                  <div className="meter">
                    {load !== 1 &&
                      layout.parts.map((p) => (
                        <i
                          key={p.id}
                          title={p.name + ' · ' + size(p.value)}
                          style={{
                            width: (p.value * 100) / Math.max(device.memory, layout.used) + '%',
                            background: p.color,
                          }}
                        />
                      ))}
                  </div>
                  <div className="layer-range">
                    {indices(s.layers).map((i) => (
                      <i key={i} className={frame?.layer === i + 1 ? 'current' : ''} />
                    ))}
                  </div>
                  <small>All {s.layers} layers · One copy shared by both processors</small>
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="host-row">
                <button className={'host' + (diskActive ? ' busy' : '')} onClick={() => open('settings')}>
                  <Board type="ssd" />
                  <span>
                    SSD<small>{size(weights + host + layout.ngram)}</small>
                  </span>
                </button>
                <div className={'link' + (diskActive ? ' busy' : '')}>
                  <small>{s.disk} GB/s</small>
                  <i />
                </div>
                <button
                  className={'host' + ((load && !complete) || diskActive || transferring ? ' busy' : '')}
                  onClick={() => open('settings')}
                >
                  <Board type="ram" />
                  <span>
                    RAM<small>{size(ramUsage)}</small>
                  </span>
                </button>
                <div className={'link' + (busyCPU ? ' busy' : '')}>
                  <small>{s.ram} GB/s</small>
                  <i />
                </div>
                <button
                  className={'host' + (busyCPU ? ' busy' : '')}
                  onClick={() => {
                    setLoad(0)
                    if (s.cpu) jump(gpuLayers + 1)
                    else open('settings')
                  }}
                >
                  <Board type="cpu" />
                  <span>
                    CPU<small>{s.cpu ? 'L' + (gpuLayers + 1) + '–' + s.layers : 'Idle'}</small>
                  </span>
                </button>
              </div>
              <div className={'trunk' + (transferring ? ' busy' : '') + (toCPU && !load ? ' upstream' : '')}>
                <i />
                <small>PCIe · {s.link} GB/s</small>
              </div>
              <div className={'devices count-' + s.cards + (backToFirst && !load ? ' returning' : '')}>
                {shards.map((card) => {
                  const busy = load
                    ? load === card.id + 2
                    : frame?.stage !== 'fetch' && destination === 'GPU ' + (card.id + 1)
                  const empty = load > 0 && load < card.id + 2
                  return (
                    <button
                      key={card.id}
                      aria-label={'Inspect GPU ' + (card.id + 1)}
                      onClick={() => {
                        setLoad(0)
                        jump(card.first)
                      }}
                      className={
                        'gpu-unit' + (busy ? ' busy' : '') + (card.peak > device.memory ? ' full' : '')
                      }
                    >
                      <div className="card-identity">
                        <Board type="gpu" />
                        <div>
                          GPU {card.id + 1}
                          <small>
                            L{card.first}–{card.last}
                          </small>
                        </div>
                      </div>
                      <div className="card-usage">
                        <div className="row">
                          <b>{size(empty ? 0 : card.peak)}</b>
                          <span>{device.memory} GiB</span>
                        </div>
                        <div className="vram" key={empty ? 'empty' : 'loaded'}>
                          {!empty &&
                            [
                              card.weights,
                              card.cache,
                              layout.activation / s.cards,
                              layout.parts[3].value / s.cards,
                            ].map((n, i) => (
                              <i
                                key={i}
                                style={{
                                  width: (n * 100) / Math.max(device.memory, card.peak) + '%',
                                  background: layout.parts[i].color,
                                }}
                              />
                            ))}
                        </div>
                        <div className="layer-range">
                          {indices(card.count).map((i) => (
                            <i
                              className={
                                frame?.layer === card.first + i &&
                                !load &&
                                destination === 'GPU ' + (card.id + 1)
                                  ? 'current'
                                  : ''
                              }
                              key={i}
                            />
                          ))}
                        </div>
                      </div>
                      {card.id !== s.cards - 1 && (
                        <ArrowRight
                          className={
                            'peer' +
                            (frame?.handoff?.[0] === 'GPU ' + (card.id + 1) && !load ? ' active' : '')
                          }
                        />
                      )}
                    </button>
                  )
                })}
              </div>
            </>
          )}
          <div className="machine-status row">
            <button
              disabled={!!load || exceeds}
              onClick={() => {
                pause()
                setLoad(1)
              }}
            >
              <Download />
              {complete ? 'Loaded' : load ? 'Loading…' : 'Load model'}
            </button>
            <small>{caption}</small>
            <small>
              {device.name} × {s.cards}
            </small>
          </div>
        </div>
        {!exceeds && (
          <div className="utilization">
            {[
              { name: 'GPU compute', value: computeShare },
              { name: device.unified ? 'Shared reads' : 'VRAM reads', value: bandwidthShare },
            ].map((g) => (
              <div key={g.name}>
                <div className="row">
                  <small>{g.name}</small>
                  <b>{(g.value * 100).toFixed(1)}%</b>
                </div>
                <div className="track">
                  <i style={{ width: g.value * 100 + '%' }} />
                </div>
              </div>
            ))}
            <small>{(bandwidth / s.cards).toFixed(1)} GB/s per GPU</small>
          </div>
        )}
        <Metrics report={report} details={() => open('method')} />
      </div>
      {dialog && (
        <Dialog
          title={dialog === 'settings' ? 'Hardware settings' : 'Performance estimates'}
          close={() => setDialog('')}
        >
          {dialog === 'settings' ? (
            <div className="advanced">
              <MachineSettings s={s} update={update} />
            </div>
          ) : (
            <Method report={report} />
          )}
        </Dialog>
      )}
    </div>
  )
}
