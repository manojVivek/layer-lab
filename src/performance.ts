import { gib, measure, transfer, type Frame, type Run, type Settings } from './simulation.ts'

export function milliseconds(value: number) {
  if (value >= 1000) return (value / 1000).toFixed(2) + ' s'
  if (value > 0 && value < 0.1) return (value * 1000).toFixed(1) + ' µs'
  return value.toFixed(value < 10 ? 2 : 1) + ' ms'
}

// Device stages run serially. Within each stage arithmetic can overlap memory reads.
export function estimate(s: Settings, run: Run) {
  const layout = measure(s)
  const { gpu, cpu, embed, capacity, m, device, weights, tableRAM, historyBudget, unified, headBytes } =
    layout
  const streaming = s.backing === 'SSD'
  const coldWeights = weights + tableRAM + (streaming ? 0 : layout.host)
  const diskMs = (coldWeights * gib) / (s.disk * 1e6)
  const cpuWeights = cpu.activeBytes
  const buffer = Math.max(
    s.cpu ? cpuWeights / s.cpu : 0,
    transfer(s, Math.min(s.active, s.experts - s.cache)).bytes,
  )
  const residentRAM = tableRAM + (streaming ? buffer / gib : layout.host)
  let streamingMs = 0
  const uploadMs = unified ? 0 : (weights * gib) / (s.link * 1e6)
  const cpuCache = cpu.cache
  const crossings = s.cards - 1 + (s.cpu ? 1 : 0) + (s.cards > 1 || s.cpu ? 1 : 0)
  const handoffBytes = s.width * 2 * s.batch
  const bandwidth = device.bandwidth * 0.7
  const cpuCompute = 1
  let gpuMs = 0,
    cpuMs = 0,
    expertMs = 0,
    handoffMs = 0
  let computeMs = 0,
    memoryMs = 0,
    bytesRead = 0,
    ttft = 0

  const passes: {
    frame: Frame
    gpuTime: number
    cpuTime: number
    crossingTime: number
    gpuMath: number
    gpuBytes: number
    cpuDiskTime: number
    end: number
  }[] = []
  function forward(frame: Frame, positions: number, history: number) {
    const copied = transfer(s, frame.stage === 'verify' ? 0 : frame.copied)
    expertMs += copied.ms
    if (streaming) streamingMs += (cpuWeights + copied.bytes) / (s.disk * 1e6)
    const tokens = positions * s.batch
    const historyLength = Math.min(capacity, history + (positions + 1) / 2)
    const attended = Math.min(historyLength, historyBudget)
    const attentionOps = 2 * m.heads * (s.mla ? 320 : 2 * m.headDim) * attended
    // Each batch shares one illustrative route. Sparse layers scan the index
    // but read only the selected KV blocks. Linear layers read a fixed state.
    const ops = (section: typeof gpu) =>
      tokens * (2 * section.active + section.kvLayers * attentionOps + section.linear * 4 * 32 * 128 * 128)
    const bytes = (section: typeof gpu) =>
      section.activeBytes +
      section.kvPerToken * attended * s.batch +
      (section.state + (section.index * historyLength) / capacity) * gib
    const gpuBytes = bytes(gpu) + headBytes
    const gpuMath = (ops(gpu) + 2 * embed * s.batch) / (s.compute * 1e9)
    const gpuReads = gpuBytes / (bandwidth * 1e6)
    computeMs += gpuMath
    memoryMs += gpuReads
    bytesRead += gpuBytes
    const gpuTime = Math.max(gpuMath, gpuReads)
    const cpuTime = Math.max(ops(cpu) / (cpuCompute * 1e9), bytes(cpu) / (s.ram * 1e6))
    const crossingTime = 0.01 + (handoffBytes * positions) / (s.link * 1e6)
    gpuMs += gpuTime
    cpuMs += cpuTime
    handoffMs += crossings * crossingTime
    passes.push({
      frame,
      gpuTime,
      cpuTime,
      crossingTime,
      gpuMath,
      gpuBytes,
      cpuDiskTime: streaming ? cpuWeights / (s.disk * 1e6) : 0,
      end: elapsed(),
    })
  }

  const elapsed = () => gpuMs + cpuMs + expertMs + handoffMs + streamingMs
  for (const frame of run.frames) {
    if (frame.stage === 'verify') {
      forward(frame, frame.drafts!.length, frame.committed)
    }
    if (frame.stage !== 'sample' && frame.stage !== 'reason') continue
    const history = frame.pass === 0 ? s.prefix : Math.max(0, frame.previousWritten - 1)
    forward(frame, frame.pass === 0 ? run.prompt.length : 1, history)
    if (frame.stage === 'sample' && !ttft) ttft = elapsed()
  }
  const time = elapsed()
  const costs = [
    { name: 'GPU', ms: gpuMs, color: '#9685ef' },
    { name: 'CPU', ms: cpuMs, color: '#77a6e5' },
    { name: 'Experts', ms: expertMs, color: '#ff8144' },
    { name: 'Handoffs', ms: handoffMs, color: '#45bd9a' },
  ]
  if (streamingMs) costs.push({ name: 'SSD', ms: streamingMs, color: '#e68bad' })
  const dominant = costs.reduce((a, b) => (a.ms >= b.ms ? a : b))
  const bound =
    dominant.name === 'SSD'
      ? 'SSD reads'
      : dominant.name === 'GPU'
        ? memoryMs >= computeMs
          ? unified
            ? 'Unified bandwidth'
            : 'VRAM bandwidth'
          : 'GPU compute'
        : dominant.name === 'Experts'
          ? 'Expert transfers'
          : dominant.name === 'CPU'
            ? 'CPU layers'
            : 'Device transfers'
  return {
    passes,
    computeMs,
    memoryMs,
    diskMs,
    residentRAM,
    uploadMs,
    loadMs: diskMs + uploadMs,
    cpuCache,
    crossings,
    handoffBytes,
    computeShare: computeMs / time / s.cards,
    bandwidth: bytesRead / time / 1e6,
    bandwidthShare: bytesRead / time / 1e6 / device.bandwidth / s.cards,
    costs,
    time,
    ttft,
    rate: (run.words.length * s.batch * 1000) / time,
    bound,
    layout,
  }
}
