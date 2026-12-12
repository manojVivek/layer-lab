export const models = [
  {
    name: 'Qwen3-30B-A3B',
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
    layers: 28,
    width: 2048,
    heads: 16,
    groups: 8,
    experts: 0,
    intermediate: 6144,
    tied: true,
  },
]

export const devices = [
  { name: 'RTX 3060', memory: 12, bandwidth: 360 },
  { name: 'RTX 4080', memory: 16, bandwidth: 716.8 },
  { name: 'RTX 4090', memory: 24, bandwidth: 1008 },
  { name: 'A6000', memory: 48, bandwidth: 768 },
  { name: 'H100 SXM', memory: 80, bandwidth: 3350 },
]

export const initial = {
  model: 0,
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
export const cacheElements = (s: Settings) => (s.mla ? 512 + 64 : 2 * 128 * s.groups)
export const thinking = (s: Settings) => ['Off', 'Low', 'Med', 'High'].indexOf(s.effort) * 2
export const indices = (n: number) => Array.from({ length: n }, (_, i) => i)

export function preset(s: Settings, model: number) {
  const { layers, groups, width, experts } = models[model]
  return {
    ...s,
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

export function layerDevice(s: Settings, layer: number) {
  const count = s.layers - s.cpu
  if (layer > count) return 'CPU'
  return s.cards === 1 ? 'GPU' : 'GPU ' + (1 + Math.floor(((layer - 1) * s.cards) / count))
}

export function measure(s: Settings) {
  const m = models[s.model]
  const device = devices[s.gpu]
  const gpuLayers = s.layers - s.cpu
  const embed = 151936 * s.width
  const ends = (m.tied ? 1 : 2) * embed + s.width
  // Illustrative MLA with direct queries, 128 content + 64 positional channels
  // per head, a 512-wide latent and 128-wide values.
  const attention = s.mla
    ? s.width * (m.heads * (192 + 128) + 576) + 512 * m.heads * 256
    : 2 * s.width * 128 * (m.heads + s.groups)
  const ffn = expertWeights(s)
  const fixed = attention + s.width * s.experts + 2 * s.width + 256
  const layer = fixed + ffn * (s.experts || 1)
  const activeLayer = fixed + ffn * (s.active || 1)
  const total = layer * s.layers + ends
  const active = activeLayer * s.layers + ends
  const slots = s.experts ? s.cache : 1
  const weights = (((fixed + slots * ffn) * gpuLayers + ends) * s.bits) / 8 / gib
  const host = (total * s.bits) / 8 / gib - weights
  const kvPerToken = (cacheElements(s) * gpuLayers * s.kvBits) / 8
  const capacity = s.window || s.context
  const kv = (s.batch * capacity * kvPerToken) / gib
  // A teaching estimate for one prefill chunk with FP16 intermediates.
  const chunk = Math.min(s.context, 512)
  const scratch = s.flash ? 0 : m.heads * chunk * s.context
  const activation =
    (2 * s.batch * (chunk * (s.width * 6 + 2 * m.intermediate * (s.active || 1)) + scratch)) / gib
  const runtime = 0.75 * s.cards
  const allocatedActivations = activation * s.cards
  const used = weights + kv + allocatedActivations + runtime
  const totalMemory = device.memory * s.cards
  // Input and output live together on the first device, including tied embeddings.
  const perLayer = ((fixed + slots * ffn) * s.bits) / 8 / gib
  const shards = indices(s.cards).map((id) => {
    const first = Math.ceil((id * gpuLayers) / s.cards) + 1
    const last = Math.ceil(((id + 1) * gpuLayers) / s.cards)
    const count = last - first + 1
    const localWeights = count * perLayer + (id === 0 ? (ends * s.bits) / 8 / gib : 0)
    const cache = (kv * count) / gpuLayers
    const peak = localWeights + cache + activation + runtime / s.cards
    return { id, first, last, count, weights: localWeights, cache, peak }
  })
  const largest = shards.reduce((a, b) => (a.peak >= b.peak ? a : b))
  const exceeds = largest.peak > device.memory
  const parts = [
    { id: 'memory', name: 'Model weights', value: weights, color: '#a597f5' },
    { id: 'cache', name: 'KV cache', value: kv, color: '#64cdb0' },
    { id: 'activation', name: 'Activations', value: allocatedActivations, color: '#ff995e' },
    { id: 'runtime', name: 'Runtime overhead', value: runtime, color: '#9ebbe4' },
  ] as const
  const readMs = ((gpuLayers * activeLayer + embed) * s.bits) / 8 / (device.bandwidth * 1e6)
  return {
    m,
    device,
    gpuLayers,
    totalMemory,
    shards,
    largest,
    exceeds,
    activeLayer,
    layer,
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
  const bytes = ((expertWeights(s) * s.bits) / 8) * experts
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
