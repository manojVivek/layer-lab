import { configure, devices, layerDevice, measure, trace, transfer, type Settings } from './simulation.ts'
import { estimate } from './performance.ts'

export const resources = ['GPU', 'CPU', 'Experts', 'Handoffs', 'SSD'] as const
export type Resource = (typeof resources)[number]
export type Interval = {
  resource: Resource
  start: number
  end: number
  layer: number
  label: string
  compute: number
  bytes: number
  phase: string
}

export function challenger(s: Settings) {
  const gpu = devices.findIndex((d) => d.name === (devices[s.gpu].memory === 16 ? 'RTX 4090' : 'RTX 5060 Ti'))
  let other = configure(s, { gpu })
  if (measure(other).exceeds && other.experts) {
    other = configure(other, { cache: Math.max(other.active, Math.floor(other.cache / 2)) })
  }
  return other
}

// Allocate each warm pass across layers for playback. Timings come from the
// hardware estimator, while the transfer order follows the actual trace routes.
export function racePlan(s: Settings, lesson: number) {
  const run = trace(s, lesson)
  const report = estimate(s, run)
  const { layout } = report
  const intervals: Interval[] = []
  const arrivals: number[] = []
  let time = 0
  for (const pass of report.passes) {
    const { frame, gpuTime, cpuTime, crossingTime, gpuMath, gpuBytes, cpuDiskTime } = pass
    const verify = frame.stage === 'verify'
    const phase = verify
      ? 'Verify ' + frame.drafts!.length + ' drafts'
      : frame.stage === 'reason'
        ? 'Reasoning ' + frame.token
        : frame.pass === 0
          ? 'Prefill'
          : 'Decode'
    let device = layerDevice(s, 1)
    function add(resource: Resource, ms: number, layer: number, label: string) {
      if (ms <= 0) return
      const fraction = resource === 'GPU' ? ms / gpuTime : 0
      intervals.push({
        resource,
        start: time,
        end: time + ms,
        layer,
        label,
        phase,
        compute: fraction * gpuMath,
        bytes: fraction * gpuBytes,
      })
      time += ms
    }
    const headTime = (gpuTime * layout.headBytes) / gpuBytes
    for (let layer = 1; layer <= s.layers; layer++) {
      const to = layerDevice(s, layer)
      if (device !== to) add('Handoffs', crossingTime, layer, device + ' → ' + to)
      device = to
      if (to === 'CPU') {
        add('SSD', cpuDiskTime / s.cpu, layer, 'Read CPU weights')
        add('CPU', cpuTime / s.cpu, layer, 'CPU layer ' + layer)
      } else {
        const misses = verify ? 0 : frame.routes[layer - 1].misses.length
        if (misses) {
          const copy = transfer(s, misses)
          if (s.backing === 'SSD') add('SSD', copy.bytes / (s.disk * 1e6), layer, 'Read experts')
          add('Experts', copy.ms, layer, 'Fetch ' + misses + (misses === 1 ? ' expert' : ' experts'))
        }
        add('GPU', (gpuTime - headTime) / layout.gpuLayers, layer, to + ' layer ' + layer)
      }
    }
    const first = layerDevice(s, 1)
    if (device !== first) add('Handoffs', crossingTime, s.layers, device + ' → ' + first)
    add('GPU', headTime, s.layers, 'Output head')
    // Pin boundaries to the estimator to avoid rounding drift across hundreds of layers.
    intervals[intervals.length - 1].end = time = pass.end
    if (frame.stage === 'sample') arrivals.push(time)
    if (verify) {
      // The resolve event may accept several drafts or correct the first miss.
      const resolve = run.frames.find((f) => f.pass === frame.pass && f.stage === 'resolve')!
      const count = resolve.accepted! + (resolve.replacement === undefined ? 0 : 1)
      for (let i = 0; i < count; i++) arrivals.push(time)
    }
  }
  return { s, run, report, arrivals, intervals }
}

export type Plan = ReturnType<typeof racePlan>

// Token playback uses a separate clock per lane. Tokens from one verification
// have identical timestamps, so stepping through them adds no fictitious work.
export function atToken(plan: Plan, n: number) {
  const whole = Math.floor(n)
  const start = plan.arrivals[whole - 1] ?? 0
  return start + ((plan.arrivals[whole] ?? start) - start) * (n - whole)
}

export function snapshot(plan: Plan, clock: number, byToken: boolean) {
  const { report, arrivals, intervals, s } = plan
  const time = Math.min(report.time, byToken ? atToken(plan, clock) : clock)
  const count = byToken
    ? Math.min(arrivals.length, Math.floor(clock))
    : arrivals.filter((t) => t <= time).length
  const done = count === arrivals.length
  const costs = { GPU: 0, CPU: 0, Experts: 0, Handoffs: 0, SSD: 0 }
  let current: Interval | undefined
  let compute = 0,
    bytes = 0
  for (const segment of intervals) {
    const duration = segment.end - segment.start
    const spent = Math.min(duration, time - segment.start)
    costs[segment.resource] += spent
    compute += (segment.compute * spent) / duration
    bytes += (segment.bytes * spent) / duration
    if (time < segment.end) {
      current = segment
      break
    }
  }
  const rate = time ? (1000 * count * s.batch) / time : 0
  const utilization = time ? (100 * compute) / time / s.cards : 0
  const bandwidth = time ? bytes / time / 1e6 / s.cards : 0
  return { time, count, done, current, costs, rate, utilization, bandwidth }
}
export type Snapshot = ReturnType<typeof snapshot>
