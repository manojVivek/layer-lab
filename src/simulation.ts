import { backbone, checkpoints, tableParams, draftParams, routedParams } from './checkpoints.ts'
export const models = [
  {
    name: 'Qwen3-30B-A3B',
    vocab: 151936,
    headDim: 128,
    layers: 48,
    width: 2048,
    heads: 32,
    groups: 4,
    experts: 128,
    intermediate: 768,
    tied: false,
  },
  {
    name: 'Qwen3-8B',
    vocab: 151936,
    headDim: 128,
    layers: 36,
    width: 4096,
    heads: 32,
    groups: 8,
    experts: 0,
    intermediate: 12288,
    tied: false,
  },
  {
    name: 'Qwen3-1.7B',
    vocab: 151936,
    headDim: 128,
    layers: 28,
    width: 2048,
    heads: 16,
    groups: 8,
    experts: 0,
    intermediate: 6144,
    tied: true,
  },
  {
    name: 'Qwen4-35B-A3B',
    vocab: 248320,
    headDim: 256,
    layers: 40,
    width: 2048,
    heads: 16,
    groups: 2,
    experts: 256,
    intermediate: 512,
    tied: false,
    hybrid: true,
  },
]

export const devices = [
  { name: 'RTX 3060', memory: 12, bandwidth: 360 },
  { name: 'RTX 4080', memory: 16, bandwidth: 716.8 },
  { name: 'RTX 4090', memory: 24, bandwidth: 1008 },
  { name: 'RTX 5060 Ti', memory: 16, bandwidth: 448 },
  { name: 'A6000', memory: 48, bandwidth: 768 },
  { name: 'H100 SXM', memory: 80, bandwidth: 3350 },
  { name: 'M4 Max', memory: 64, bandwidth: 546, unified: true },
]

export const initial = {
  model: 0,
  variant: '',
  tableOnDisk: false,
  gpu: 2,
  cards: 1,
  disk: 5,
  backing: 'RAM',
  ram: 60,
  compute: 80,
  bits: 4,
  mla: false,
  kvBits: 16,
  context: 8192,
  batch: 1,
  active: 8,
  cache: 128,
  groups: 4,
  layers: 48,
  width: 2048,
  experts: 128,
  cpu: 0,
  flash: true,
  effort: 'Off',
  mtp: false,
  draft: 3,
  temperature: 0.8,
  topK: 5,
  topP: 0.95,
  limit: 8,
  prefix: 0,
  window: 0,
  link: 24,
}
export type Settings = typeof initial
export type Part =
  | 'embedding'
  | 'attention'
  | 'cache'
  | 'experts'
  | 'stack'
  | 'output'
  | 'mtp'
  | 'reasoning'
  | 'bus'
  | 'memory'
  | 'activation'
  | 'runtime'
export const names: Record<Part, string> = {
  embedding: 'Token embedding',
  attention: 'Attention',
  cache: 'KV cache',
  experts: 'MoE experts',
  stack: 'Transformer layers',
  output: 'Output head',
  mtp: 'Multi-token prediction',
  reasoning: 'Reasoning effort',
  bus: 'PCIe transfers',
  memory: 'Model weights',
  activation: 'Activations',
  runtime: 'Runtime overhead',
}

export const pretty = (num: number) => num.toLocaleString('en-US')
export const billions = (n: number) => (n / 1e9).toFixed(n < 1e10 ? 2 : 1) + 'B'
export const gib = 2 ** 30
export const size = (n: number) => (n > 0 && n < 0.1 ? (n * 1024).toFixed(1) + ' MiB' : n.toFixed(2) + ' GiB')
// Packed bytes for 256 weights including block scales, minima and high bits.
export const ggufTypes = [
  { name: 'Q4_K', bytes: 144 },
  { name: 'Q5_K', bytes: 176 },
  { name: 'Q6_K', bytes: 210 },
  { name: 'Q8_0', bytes: 272 },
]
export const bitsLabel = (n: number) =>
  ggufTypes.find((t) => t.bytes / 32 === n)?.name ?? (n === 16 ? 'FP16' : 'INT' + n)
export const attentionTypes = ['MHA', 'GQA', 'MQA', 'MLA']
export function attentionName(s: Settings) {
  if (s.mla) return 'MLA'
  if (s.groups === 1) return 'MQA'
  return s.groups === models[s.model].heads ? 'MHA' : 'GQA'
}
export function attentionSettings(s: Settings, type: string) {
  const model = models[s.model]
  return { mla: type === 'MLA', groups: type === 'MHA' ? model.heads : type === 'MQA' ? 1 : model.groups }
}
export const cacheElements = (s: Settings) => (s.mla ? 512 + 64 : 2 * models[s.model].headDim * s.groups)
export const thinking = (s: Settings) => ['Off', 'Low', 'Med', 'High'].indexOf(s.effort) * 2
export const indices = (n: number) => Array.from({ length: n }, (_, i) => i)

export function preset(s: Settings, model: number) {
  const { layers, groups, width, experts } = models[model]
  return {
    ...s,
    variant: '',
    tableOnDisk: false,
    mla: false,
    model,
    layers,
    groups,
    width,
    experts,
    active: experts ? 8 : 0,
    cache: experts,
    cpu: 0,
  }
}

export function checkpoint(s: Settings) {
  return models[s.model].hybrid ? checkpoints.find((c) => c.name === s.variant) : undefined
}
export const formatName = (s: Settings) => checkpoint(s)?.name ?? bitsLabel(s.bits)
export const expertBits = (s: Settings) => {
  const file = checkpoint(s)
  return file ? (file.routed * 8) / routedParams : s.bits
}

// The same transitions apply in the main view and the comparison editor.
export function configure(s: Settings, change: Partial<Settings>) {
  const next = { ...s, ...change }
  if (change.variant && change.variant !== s.variant && change.model === undefined) {
    // Restore the published architecture after a custom experiment, keeping runtime controls.
    const m = models[s.model]
    Object.assign(next, {
      width: m.width,
      layers: m.layers,
      experts: m.experts,
      groups: m.groups,
      mla: false,
      cpu: Math.min(s.cpu, m.layers - s.cards),
      cache: s.cache === s.experts ? m.experts : s.cache,
    })
  }
  const m = models[next.model]
  if (
    !m.hybrid ||
    next.layers !== m.layers ||
    next.width !== m.width ||
    next.experts !== m.experts ||
    next.mla ||
    next.groups !== m.groups ||
    (change.bits !== undefined && change.variant === undefined)
  )
    next.variant = ''
  if (devices[next.gpu].unified)
    Object.assign(next, { cards: 1, cpu: 0, cache: next.experts, backing: 'RAM' })
  return next
}

export function layerDevice(s: Settings, layer: number) {
  const count = s.layers - s.cpu
  if (layer > count) return 'CPU'
  return s.cards === 1 ? 'GPU' : 'GPU ' + (1 + Math.floor(((layer - 1) * s.cards) / count))
}

export function measure(s: Settings) {
  const m = models[s.model]
  const device = devices[s.gpu]
  const gpuLayers = s.layers - s.cpu
  const embed = m.vocab * s.width
  const ends = (m.tied ? 1 : 2) * embed + s.width
  const ffn = expertWeights(s)
  const packed = (parameters: number) => (parameters * s.bits) / 8 / gib
  const file = checkpoint(s)
  const unified = !!device.unified
  const ngram = file ? file.table / gib : m.hybrid ? packed(tableParams) : 0
  const draft = file ? file.draft / gib : m.hybrid ? packed(draftParams) : 0
  const draftWeights = s.mtp ? draft : 0
  const tableRAM = s.tableOnDisk ? 0 : ngram
  const sharedTable = unified ? tableRAM : 0
  const expertBytes = (ffn * expertBits(s)) / 8
  const endWeights = file ? (file.embed + file.head) / gib : packed(ends)
  const headBytes = file?.head ?? (embed * s.bits) / 8
  const capacity = s.window || s.context
  const kvBytes = (cacheElements(s) * s.kvBits) / 8
  // Gated queries and a 4-query, 1-key indexer in Qwen Sparse Attention.
  const attention = s.mla
    ? s.width * (m.heads * (192 + 128) + 576) + 512 * m.heads * 256
    : s.width * (m.headDim * ((m.hybrid ? 3 : 2) * m.heads + 2 * s.groups) + (m.hybrid ? 640 : 0))
  // Gated DeltaNet projects Q,K (16 × 128 each), V, gate and output (32 × 128 each).
  const delta = s.width * (2 * 2048 + 3 * 4096 + 2 * 32) + 8192 * 4
  // One shared expert and two four-branch residual mixers of rank 256 per hybrid block.
  const shared = m.hybrid ? ffn + s.width + 2 * (4 * s.width * (256 + 256 + 4)) : 0
  const fixed = shared + s.width * s.experts + 2 * s.width + 2 * m.headDim
  const through = (n: number) => (m.hybrid ? Math.floor(n / 4) : n)
  function section(first: number, last: number) {
    const count = last - first + 1
    const kvLayers = through(last) - through(first - 1)
    const linear = count - kvLayers
    const common = fixed * count + kvLayers * attention + linear * delta
    const active = common + count * ffn * (s.active || 1)
    const total = common + count * ffn * (s.experts || 1)
    // Mixed files use the measured payload per group, averaged over layers for sharding.
    const weightBytes = file ? ((file.routed + file.rest) * count) / m.layers : (total * s.bits) / 8
    const activeBytes = file
      ? (((file.routed * s.active) / m.experts + file.rest) * count) / m.layers
      : (active * s.bits) / 8
    const kvPerToken = kvLayers * kvBytes
    const kv = (s.batch * capacity * kvPerToken) / gib
    // FP32 recurrent matrices, three FP16 convolution history rows and one
    // FP16 index key per four positions in each sparse attention layer.
    const state = (s.batch * linear * (32 * 128 * 128 * 4 + 3 * 8192 * 2)) / gib
    const index = m.hybrid && !s.mla ? (s.batch * kvLayers * Math.ceil(capacity / 4) * 128 * 2) / gib : 0
    return {
      weightBytes,
      activeBytes,
      count,
      kvLayers,
      linear,
      active,
      total,
      kvPerToken,
      kv,
      state,
      index,
      cache: kv + state + index,
    }
  }
  const gpu = section(1, gpuLayers)
  const cpu = section(gpuLayers + 1, s.layers)
  const total = file ? backbone : gpu.total + cpu.total + ends
  const active = gpu.active + cpu.active + ends - (m.hybrid ? embed - s.width : 0)
  const offloaded = expertBytes * (s.experts - s.cache)
  const weights = (gpu.weightBytes - offloaded * gpuLayers) / gib + endWeights + draftWeights
  const host = (cpu.weightBytes + offloaded * gpuLayers) / gib
  const { kv, kvPerToken } = gpu
  // A teaching estimate for one prefill chunk with FP16 intermediates.
  const chunk = Math.min(s.context, 512)
  const historyBudget = m.hybrid && !s.mla ? 2048 : Infinity
  const scratch = s.flash || !gpu.kvLayers ? 0 : m.heads * chunk * Math.min(s.context, historyBudget)
  const activation =
    (2 *
      s.batch *
      (chunk * (s.width * 6 + 2 * m.intermediate * ((s.active || 1) + (m.hybrid ? 1 : 0))) + scratch)) /
    gib
  const runtime = 0.75 * s.cards
  const allocatedActivations = activation * s.cards
  const used = weights + sharedTable + gpu.cache + allocatedActivations + runtime
  const totalMemory = device.memory * s.cards
  // Input and output live together on the first device, including tied embeddings.
  const shards = indices(s.cards).map((id) => {
    const first = Math.ceil((id * gpuLayers) / s.cards) + 1
    const last = Math.ceil(((id + 1) * gpuLayers) / s.cards)
    const { count, weightBytes, cache } = section(first, last)
    const localWeights =
      (weightBytes - count * offloaded) / gib + (id === 0 ? endWeights + draftWeights + sharedTable : 0)
    const peak = localWeights + cache + activation + runtime / s.cards
    return { id, first, last, count, weights: localWeights, cache, peak }
  })
  const largest = shards.reduce((a, b) => (a.peak >= b.peak ? a : b))
  const exceeds = largest.peak > device.memory
  const parts = [
    { id: 'memory', name: 'Model weights', value: weights + sharedTable, color: '#a597f5' },
    { id: 'cache', name: m.hybrid ? 'KV + state' : 'KV cache', value: gpu.cache, color: '#64cdb0' },
    { id: 'activation', name: 'Activations', value: allocatedActivations, color: '#ff995e' },
    { id: 'runtime', name: 'Runtime overhead', value: runtime, color: '#9ebbe4' },
  ] as const
  const readMs = (gpu.activeBytes + headBytes) / (device.bandwidth * 1e6)
  return {
    m,
    device,
    gpuLayers,
    totalMemory,
    shards,
    largest,
    exceeds,
    gpu,
    cpu,
    firstLayer: section(1, 1).total,
    historyBudget,
    ngram,
    tableRAM,
    draft,
    file,
    unified,
    headBytes,
    expertBytes,
    draftWeights,
    embed,
    total,
    active,
    weights,
    host,
    capacity,
    kvPerToken,
    kv,
    activation: allocatedActivations,
    used,
    parts,
    readMs,
    ffn,
  }
}

export const bankExamples = [
  { clue: 'river', words: 'where the water met the green grass .' },
  { clue: 'savings', words: 'where people came to deposit their money .' },
  { clue: 'old', words: 'and kept walking along the busy road .' },
].map(({ clue, words }) => ({
  clue,
  words,
  prompt: 'We passed the ' + clue + ' bank',
  alternate: 'near before as in',
  pieces: undefined,
}))

export const lessons = [
  {
    prompt: 'The capital of France is',
    words: 'Paris , a city on the Se ine river .',
    alternate: 'Lyon Nice Bordeaux Madrid',
  },
  {
    prompt: 'The sky is',
    words: 'blue because air sc atters light from the sun .',
    alternate: 'clear bright dark cloudy',
  },
  {
    prompt: 'A neural network learns by',
    words: 'adjusting its weights to reduce the prediction error .',
    alternate: 'updating tuning changing refining',
  },
  {
    prompt: 'Two plus two equals',
    words: 'four , the sum of two identical numbers .',
    alternate: 'zero five three six',
  },
  {
    prompt: 'A sunflower needs',
    pieces: ['A', 'sun', 'flower', 'needs'],
    words: 'sunlight and water to grow and bloom .',
    alternate: 'water air light the',
  },
  ...bankExamples,
]
export const bankLesson = lessons.indexOf(bankExamples[0])

export const sampleLogits = [3.8, 2.7, 2.3, 1.6, 1]
export const sampleDraw = (offset: number) => (offset ? 0.16 : 0.56)

export function distribution(s: Settings, lesson: number, offset: number) {
  const example = lessons[lesson]
  const words = example.words.split(' ')
  const alternatives = offset
    ? ['and', 'it', 'the', 'a', 'of'].filter((w) => w !== words[offset])
    : example.alternate.split(' ')
  const logits = sampleLogits
  const p = logits.map((v, i) => (i < s.topK ? Math.exp((v - logits[0]) / s.temperature) : 0))
  const sum = (a: number[]) => a.reduce((x, y) => x + y, 0)
  const cutoff = s.topP * sum(p)
  for (let i = 1; i < p.length; i++) {
    if (sum(p.slice(0, i)) >= cutoff) p[i] = 0
  }
  const norm = sum(p)
  return p.map((n, i) => ({ word: i ? alternatives[i - 1] : words[offset], probability: n / norm }))
}

// The same layer and pass always request the same experts, regardless of cache size.
export function routeForToken(s: Settings, pass: number, layer: number) {
  let seed = (pass + 1) * 73591 + layer * 17593
  const pool = indices(s.experts)
  return indices(s.active).map(() => {
    seed = (seed * 48271) % 2147483647
    return pool.splice(seed % pool.length, 1)[0]
  })
}
function dispatch(s: Settings, pass: number, layer: number, previous: number[]) {
  const selected = routeForToken(s, pass, layer)
  if (layer > s.layers - s.cpu) return { selected, misses: [], evicted: [], before: [], resident: [] }
  const misses = selected.filter((id) => !previous.includes(id))
  // Protect every expert needed by this dispatch before replacing the oldest idle entries.
  const idle = previous.filter((id) => !selected.includes(id))
  const evicted = idle.slice(0, misses.length)
  const resident = [...idle.slice(misses.length), ...selected]
  return { selected, misses, evicted, before: previous, resident }
}
type Routing = ReturnType<typeof dispatch>
export function route(s: Settings, frame: Frame | undefined, layer: number) {
  const result = frame?.routes[layer - 1] ?? dispatch(s, 0, layer, indices(s.cache))
  const pending =
    !!frame &&
    (layer > frame.layer ||
      (layer === frame.layer &&
        ['read', 'route', 'fetch', 'transfer', 'embed', 'lookup', 'project', 'prefill'].includes(
          frame.stage,
        )))
  return { ...result, pending, resident: pending ? result.before : result.resident }
}

export type Stage =
  | 'embed'
  | 'lookup'
  | 'project'
  | 'logits'
  | 'prefill'
  | 'read'
  | 'route'
  | 'fetch'
  | 'transfer'
  | 'compute'
  | 'handoff'
  | 'sweep'
  | 'reason'
  | 'sample'
  | 'propose'
  | 'verify'
  | 'resolve'
  | 'write'
export interface Frame {
  part: Part
  stage: Stage
  action: string
  offset: number
  token: number
  committed: number
  written: number
  previousWritten: number
  layer: number
  pass: number
  handoff?: [string, string]
  input: string
  routes: Routing[]
  copied: number
  duration: number
  drafts?: string[]
  targets?: string[]
  accepted?: number
  replacement?: string
}
function expertWeights(s: Settings) {
  return 3 * s.width * models[s.model].intermediate
}
export function transfer(s: Settings, experts: number) {
  const bytes = devices[s.gpu].unified ? 0 : ((expertWeights(s) * expertBits(s)) / 8) * experts
  return { bytes, volume: bytes ? size(bytes / gib) : '0 MiB', ms: bytes / (s.link * 1e6) }
}

export function trace(s: Settings, lesson: number) {
  const frames: Frame[] = []
  const prompt = lessons[lesson].pieces ?? lessons[lesson].prompt.split(' ')
  const words: string[] = []
  const reasoning = thinking(s)
  const promptCount = s.prefix + prompt.length
  const capacity = s.window || s.context
  let token = 0
  let pass = 0
  let layer = 1
  let copied = 0
  let routes: Routing[] = []
  let input = prompt.at(-1)!
  let written = s.prefix
  function add(stage: Stage, part: Part, action: string, duration: number, extra: Partial<Frame> = {}) {
    frames.push({
      previousWritten: frames.at(-1)?.written ?? written,
      input,
      stage,
      part,
      action,
      duration,
      offset: words.length,
      token,
      committed: Math.min(capacity, written),
      written,
      layer,
      pass,
      routes,
      copied,
      ...extra,
    })
  }
  function sample(offset: number) {
    const candidates = distribution(s, lesson, offset)
    const draw = sampleDraw(offset)
    let cumulative = 0
    return candidates.find((c) => (cumulative += c.probability) >= draw)!.word
  }
  while (words.length < s.limit) {
    layer = 1
    copied = 0
    routes = indices(s.layers).map((i) => dispatch(s, pass, i + 1, routes[i]?.resident ?? indices(s.cache)))
    if (pass === 0) add('embed', 'embedding', 'Tokenize prompt', 1100)
    add('lookup', 'embedding', 'Look up vectors', 850)
    add('project', 'attention', 'Form Q, K and V', 850)
    if (pass === 0) {
      written = promptCount
      add('prefill', 'cache', 'Prefill KV cache', 1100)
    }
    add('read', 'attention', 'Read context', 880)
    if (s.experts) {
      add('route', 'experts', 'Route to experts', 950)
      const count = routes[0].misses.length
      if (count && s.backing === 'SSD') add('fetch', 'bus', 'SSD → RAM', 950)
      if (count) add('transfer', 'bus', 'Fetch weights', 1100 + Math.min(900, transfer(s, count).ms * 500))
      copied += count
    }
    add('compute', 'experts', s.experts ? 'Run experts' : 'Feed-forward pass', 650)
    for (layer = 2; layer <= s.layers; layer++) {
      const from = layerDevice(s, layer - 1)
      const to = layerDevice(s, layer)
      if (from !== to) add('handoff', 'stack', from + ' → ' + to, 700, { handoff: [from, to] })
      const count = routes[layer - 1].misses.length
      copied += count
      const onCPU = layer > s.layers - s.cpu
      const duration =
        (onCPU ? 100 : 42 + Math.min(100, transfer(s, count).ms * 24)) +
        (s.backing === 'SSD' && (onCPU || count) ? 55 : 0)
      add('sweep', 'stack', layerDevice(s, layer) + ' layer ' + layer, duration)
    }
    layer = s.layers
    const last = layerDevice(s, layer)
    const first = layerDevice(s, 1)
    if (last !== first) add('handoff', 'stack', last + ' → ' + first, 700, { handoff: [last, first] })
    if (token < reasoning) {
      token++
      written++
      add('reason', 'reasoning', 'Reasoning ' + token + ' / ' + reasoning, 950)
    } else {
      const offset = words.length
      add('logits', 'output', 'Score candidates', 850)
      words.push(sample(offset))
      add('sample', 'output', 'Sample token', 950, { offset })
      token++
      if (s.mtp && words.length < s.limit) {
        const n = Math.min(s.draft, s.limit - words.length)
        const targets = indices(n).map((i) => sample(words.length + i))
        const drafts = [...targets]
        if (offset === 0) {
          const miss = Math.min(1, n - 1)
          drafts[miss] = targets[miss] === 'a' ? 'the' : 'a'
        }
        add('propose', 'mtp', 'Propose tokens', 1000, { drafts })
        add('verify', 'mtp', 'Verify in parallel', 1150, { drafts, targets })
        const mismatch = targets.findIndex((word, i) => word !== drafts[i])
        const accepted = mismatch === -1 ? n : mismatch
        const count = Math.min(n, accepted + 1)
        words.push(...targets.slice(0, count))
        token += count
        add('resolve', 'mtp', mismatch === -1 ? 'Accept draft' : 'Correct draft', 1450, {
          drafts,
          targets,
          accepted,
          replacement: targets[accepted],
        })
      }
      written = promptCount + token
      add('write', 'cache', 'Decode text', 900)
    }
    input = token <= reasoning ? 'R' + token : words.at(-1)!
    pass++
  }
  return {
    frames,
    words,
    prompt,
    promptCount,
    entries: [...prompt, ...indices(reasoning).map((i) => 'R' + (i + 1)), ...words],
  }
}
export type Run = ReturnType<typeof trace>
