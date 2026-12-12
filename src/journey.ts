import { indices, routeForToken, type Run, type Settings, type Stage } from './simulation.ts'

// Qwen3-8B tokenizer.json, without chat formatting. The keys are display pieces.
// Each piece here has one spacing convention in the curated examples.
const ids: Record<string, number> = {
  We: 1654,
  passed: 5823,
  bank: 6073,
  savings: 18986,
  old: 2310,
  where: 1380,
  met: 2270,
  green: 6176,
  grass: 16359,
  people: 1251,
  came: 3697,
  deposit: 16539,
  their: 862,
  money: 3220,
  kept: 8604,
  walking: 11435,
  along: 3156,
  busy: 13028,
  road: 5636,
  near: 3143,
  before: 1573,
  as: 438,
  in: 304,
  The: 785,
  capital: 6722,
  of: 315,
  France: 9625,
  is: 374,
  Paris: 12095,
  ',': 11,
  a: 264,
  city: 3283,
  on: 389,
  the: 279,
  Se: 1345,
  ine: 482,
  river: 14796,
  '.': 13,
  sky: 12884,
  blue: 6303,
  because: 1576,
  air: 3720,
  sc: 1136,
  atters: 10175,
  light: 3100,
  from: 504,
  sun: 7015,
  A: 32,
  neural: 29728,
  network: 3922,
  learns: 46210,
  by: 553,
  adjusting: 42368,
  its: 1181,
  weights: 14324,
  to: 311,
  reduce: 7949,
  prediction: 19639,
  error: 1465,
  Two: 11613,
  plus: 5519,
  two: 1378,
  equals: 16819,
  four: 3040,
  sum: 2629,
  identical: 19516,
  numbers: 5109,
  Lyon: 55201,
  Nice: 28859,
  Bordeaux: 83957,
  Madrid: 24081,
  clear: 2797,
  bright: 9906,
  dark: 6319,
  cloudy: 73549,
  updating: 21010,
  tuning: 41338,
  changing: 10018,
  refining: 73185,
  zero: 7168,
  five: 4236,
  three: 2326,
  six: 4743,
  and: 323,
  it: 432,
  flower: 38753,
  needs: 3880,
  sunlight: 39020,
  water: 3015,
  grow: 3063,
  bloom: 51454,
}
export const tokenId = (word: string): number | undefined => ids[word]
export const piece = (word: string) =>
  ['We', 'The', 'A', 'Two', 'flower', 'ine', 'atters', '.', ','].includes(word) ? word : ' ' + word
export const decode = (words: string[]) => words.map(piece).join('')

// A worked six-channel example. All values come from the same small network.
// Prefix positions with no supplied text are excluded. No pretrained weights.
export const channels = 6
const positions = indices(channels)
type Vector = number[]
function weight(seed: number, i: number) {
  const n = Math.sin((seed + 17) * 128.3 + (i + 1) * 43.2) * 9247
  return 2 * (n - Math.floor(n)) - 1
}
// Hand-set axes for a transparent semantic example. Water, money, target,
// clue flag, and two background channels. Each word still has one fixed row.
const clueRows: Record<string, Vector> = {
  river: [1, 0, 0, 1, 0, 0],
  savings: [0, 1, 0, 1, 0, 0],
  bank: [0, 0, 1, 0, 0, 0],
  We: [0, 0, 0, 0, 1, 0],
  passed: [0, 0, 0, 0, 0, 1],
  the: [0, 0, 0, 0, 1, 1],
  old: [0, 0, 0, 0, -1, 1],
}
export function embedding(word: string) {
  if (Object.hasOwn(clueRows, word)) return [...clueRows[word]]
  const id = tokenId(word) ?? 160000 + Number(word.slice(1))
  return positions.map((i) => weight(id, i))
}
const dot = (a: Vector, b: Vector) => a.reduce((total, x, i) => total + x * b[i], 0)
function rms(x: Vector) {
  const scale = Math.sqrt(dot(x, x) / channels + 1e-6)
  return x.map((n) => n / scale)
}
function project(x: Vector, seed: number) {
  return positions.map(
    (i) => x.reduce((v, n, j) => v + n * weight(seed, i * channels + j), 0) / Math.sqrt(channels),
  )
}
function softmax(x: Vector) {
  const p = x.map((v) => Math.exp(v - Math.max(...x)))
  const sum = p.reduce((a, b) => a + b, 0)
  return p.map((v) => v / sum)
}
export function attention(
  input: Vector,
  keys: Vector[],
  values: Vector[],
  layer: number,
  semantic = false,
  blockedIndex = -1,
) {
  const q = semantic ? [2 * rms(input)[2], 0, 0, 0, 0, 0] : project(rms(input), layer * 3)
  const scores = keys.map((k) => dot(q, k) / Math.sqrt(channels))
  // Apply the mask before softmax so the other positions share the remaining weight.
  const weights = softmax(scores.map((score, i) => (i === blockedIndex ? -Infinity : score)))
  const mixed = positions.map((i) => weights.reduce((sum, w, j) => sum + w * values[j][i], 0))
  const residual = input.map((v, i) => v + mixed[i])
  return { input, q, keys, values, scores, weights, mixed, residual, blockedIndex }
}
function transform(x: Vector, selected: number[], layer: number) {
  const input = rms(x)
  const branches = (selected.length ? selected : [0]).map((id) => {
    const mid = project(input, 10000 + layer * 256 + id).map((v) => Math.tanh(v))
    return project(mid, 50000 + layer * 256 + id)
  })
  const update = positions.map((i) => branches.reduce((sum, branch) => sum + branch[i], 0) / branches.length)
  return { branches, update, output: x.map((v, i) => v + update[i]) }
}

// Compute each known position once, then reuse its keys and values on later passes.
export function journeyData(s: Settings, run: Run, blockClue = false) {
  const inputs = run.frames.filter((f) => f.stage === 'read')
  const cache = indices(s.layers).map(() => ({ keys: [] as Vector[], values: [] as Vector[] }))
  return inputs.map((frame) => {
    const end = frame.written - s.prefix
    const prior = frame.pass ? inputs[frame.pass - 1].written - s.prefix : 0
    const words = run.entries.slice(Math.max(0, end - (s.window || s.context)), end)
    const snapshots = []
    for (let t = prior; t < end; t++) {
      let x = embedding(run.entries[t])
      const layers = cache.map(({ keys, values }, i) => {
        const layer = i + 1
        const norm = rms(x)
        // A single first-layer head matches bank to clue-bearing keys. The
        // value projections copy the two semantic channels with unit scale.
        const semantic = layer === 1 && run.prompt.at(-1) === 'bank'
        if (semantic) {
          keys.push([norm[3], 0, 0, 0, 0, 0])
          values.push([norm[0] / Math.sqrt(3), norm[1] / Math.sqrt(3), 0, 0, 0, 0])
        } else {
          keys.push(project(norm, layer * 3 + 1))
          values.push(project(norm, layer * 3 + 2))
        }
        if (keys.length > (s.window || s.context)) {
          keys.shift()
          values.shift()
        }
        const block = semantic && blockClue && t === run.prompt.length - 1
        const a = attention(x, [...keys], [...values], layer, semantic, block ? 3 : -1)
        const selected = t === end - 1 ? frame.routes[i].selected : routeForToken(s, t + 1, layer)
        const ff = transform(a.residual, selected, layer)
        x = ff.output
        return { ...a, ...ff, selected }
      })
      snapshots.push(layers)
    }
    return { words, layers: snapshots.at(-1)! }
  })
}
export type ExampleLayer = ReturnType<typeof journeyData>[number]['layers'][number]

export const stops = ['Split', 'Embed', 'Attend', 'Mix', 'Layers', 'Pick', 'Return']
export const stopFor: Record<Stage, number> = {
  embed: 0,
  lookup: 1,
  project: 2,
  prefill: 2,
  read: 2,
  route: 3,
  fetch: 3,
  transfer: 3,
  compute: 3,
  handoff: 4,
  sweep: 4,
  logits: 5,
  sample: 5,
  propose: 5,
  verify: 5,
  resolve: 5,
  reason: 6,
  write: 6,
}
