import { indices } from './simulation.ts'

// Each request emits one token per tick while it owns a slot.
export const requests = [
  { id: 'A', length: 2 },
  { id: 'B', length: 6 },
  { id: 'C', length: 3 },
  { id: 'D', length: 2 },
  { id: 'E', length: 4 },
  { id: 'F', length: 1 },
]
export function schedule(slots: number, continuous: boolean) {
  const starts = indices(slots).map(() => 0)
  const jobs = requests.map(({ id, length }, i) => {
    if (!continuous && i % slots === 0) starts.fill(Math.max(...starts))
    const lane = continuous ? starts.indexOf(Math.min(...starts)) : i % slots
    const start = starts[lane]
    starts[lane] += length
    return { id, length, lane, start, end: start + length }
  })
  return { jobs, ticks: Math.max(...starts) }
}

export function pageTable(tokens: number, block: number, paged: boolean) {
  const order = [5, 1, 7, 3, 0, 6, 2, 4]
  const blocks = paged ? Math.ceil(tokens / block) : 16 / block
  const pages = indices(blocks).map((i) => (paged ? order[i] : i))
  return { pages, reserved: blocks * block, unused: blocks * block - tokens }
}

export function prefixReuse(shared: number, block: number) {
  return Math.floor(shared / block) * block
}

// Greedy speculative decoding. A mismatch ends the accepted prefix.
// A full match allows one extra target token from the same verification pass.
export const sentence = ['The', 'moon', 'orbits', 'Earth', 'once', 'every', '27', 'days']
export function speculation(depth: number, firstMiss: number) {
  let offset = 0
  const rounds = []
  while (offset < sentence.length) {
    const draft = sentence.slice(offset, offset + depth)
    const targets = [...draft]
    const miss = offset === 0 && firstMiss < draft.length ? firstMiss : -1
    if (miss >= 0) draft[miss] = ['A', 'sun', 'circles', 'Mars'][miss]
    const accepted = miss < 0 ? draft.length : miss
    const extra = sentence[offset + accepted]
    const end = Math.min(offset + accepted + 1, sentence.length)
    rounds.push({ offset, draft, targets, miss, accepted, extra, end })
    offset = end
  }
  return rounds
}
