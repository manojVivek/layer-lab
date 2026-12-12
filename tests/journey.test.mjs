import { test } from 'node:test'
import assert from 'node:assert/strict'
import { initial, lessons, trace, preset, distribution, sampleDraw } from '../src/simulation.ts'
import { decode, tokenId, embedding, journeyData, stopFor } from '../src/journey.ts'
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-10, x + ' ≠ ' + y)
test('sample prompts match Qwen3 IDs and decode with whitespace intact', () => {
  const expected = [
    [785, 6722, 315, 9625, 374],
    [785, 12884, 374],
    [32, 29728, 3922, 46210, 553],
    [11613, 5519, 1378, 16819],
    [32, 7015, 38753, 3880],
    [1654, 5823, 279, 14796, 6073],
    [1654, 5823, 279, 18986, 6073],
    [1654, 5823, 279, 2310, 6073],
  ]
  lessons.forEach(({ prompt }, i) => {
    const run = trace(initial, i)
    assert.deepEqual(run.prompt.map(tokenId), expected[i])
    assert.equal(decode(run.prompt), prompt)
    for (let offset = 0; offset < initial.limit; offset++) {
      const scores = distribution(initial, i, offset)
      for (const { word } of scores) assert.ok(Number.isInteger(tokenId(word)), word)
    }
  })
  assert.equal(decode(trace(initial, 4).words), ' sunlight and water to grow and bloom.')
  assert.equal(decode(trace(initial, 0).words), ' Paris, a city on the Seine')
  assert.equal(decode(trace(initial, 1).words), ' blue because air scatters light from the')
})
test('a single stream connects embedding, attention, expert updates and successive layers', () => {
  for (const config of [initial, preset(initial, 1)]) {
    const s = { ...config, limit: 2 }
    const run = trace(s, 4)
    const passes = journeyData(s, run)
    const reads = run.frames.filter((f) => f.stage === 'read')
    for (const [i, { layers, words }] of passes.entries()) {
      assert.deepEqual(layers[0].input, embedding(words.at(-1)))
      assert.equal(layers.length, s.layers)
      for (const [j, a] of layers.entries()) {
        if (j) assert.deepEqual(a.input, layers[j - 1].output)
        assert.equal(a.keys.length, words.length)
        assert.deepEqual(a.selected, reads[i].routes[j].selected)
        close(
          a.weights.reduce((m, n) => m + n, 0),
          1,
        )
        for (const [k, v] of a.output.entries()) {
          const weighted = a.weights.reduce((sum, w, t) => sum + w * a.values[t][k], 0)
          const update = a.branches.reduce((sum, f) => sum + f[k], 0) / a.branches.length
          close(v, a.input[k] + weighted + update)
        }
      }
    }
    assert.deepEqual(passes[1].layers[0].keys.slice(0, -1), passes[0].layers[0].keys)
  }
})
test('windowed histories, draft corrections, hidden steps and offloading stay in sync', () => {
  const s = {
    ...initial,
    window: 6,
    prefix: 500,
    mtp: true,
    draft: 3,
    cache: 8,
    cpu: 6,
    cards: 2,
    effort: 'High',
    backing: 'SSD',
  }
  const run = trace(s, 0)
  const passes = journeyData(s, run)
  const stages = new Set(run.frames.map((f) => f.stage))
  for (const stage of ['project', 'resolve', 'reason', 'fetch', 'transfer', 'handoff', 'logits'])
    assert.ok(stages.has(stage))
  for (const f of run.frames) {
    assert.ok(Number.isInteger(stopFor[f.stage]))
    const { layers, words } = passes[f.pass]
    assert.equal(f.input, words.at(-1))
    assert.ok(words.length <= 6)
    assert.equal(layers[f.layer - 1].keys.length, words.length)
    assert.ok(layers[f.layer - 1].output.every(Number.isFinite))
  }
})
test('sampling bars and fixed draws agree with the emitted token after filtering', () => {
  for (const temperature of [0.1, 0.8, 2])
    for (const topP of [0.1, 1]) {
      const s = { ...initial, temperature, topP, topK: 3 }
      const run = trace(s, 4)
      run.words.forEach((word, i) => {
        let sum = 0
        const scores = distribution(s, 4, i)
        close(
          scores.reduce((v, p) => v + p.probability, 0),
          1,
        )
        assert.equal(scores.find((p) => (sum += p.probability) >= sampleDraw(i)).word, word)
      })
    }
})

test('the same bank token acquires different features from one earlier token', () => {
  const s = { ...initial, limit: 1 }
  const heads = ['river', 'savings', 'old'].map((clue) => {
    const lesson = lessons.findIndex((l) => l.prompt === 'We passed the ' + clue + ' bank')
    const run = trace(s, lesson)
    const [open] = journeyData(s, run)
    const [masked] = journeyData(s, run, true)
    const a = open.layers[0],
      b = masked.layers[0]
    assert.deepEqual(a.input, embedding('bank'))
    assert.deepEqual(a.keys, b.keys)
    assert.deepEqual(a.values, b.values)
    assert.equal(b.weights[3], 0)
    close(
      b.weights.reduce((x, y) => x + y),
      1,
    )
    assert.deepEqual(b.residual, b.input)
    if (clue !== 'old') {
      assert.ok(a.weights[3] > 0.85)
      assert.notDeepEqual(open.layers[1].input, masked.layers[1].input)
    }
    return a
  })
  const [river, savings, old] = heads
  assert.deepEqual(river.weights, savings.weights)
  assert.deepEqual(river.q, savings.q)
  assert.ok(river.mixed[0] > 0 && river.mixed[1] === 0)
  assert.ok(savings.mixed[1] > 0 && savings.mixed[0] === 0)
  assert.deepEqual(old.input, old.residual)
})
