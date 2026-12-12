import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  attentionSettings,
  attentionName,
  measure,
  initial,
  ggufTypes,
  models,
  preset,
  routeForToken,
  trace,
  bitsLabel,
  gib,
} from '../src/simulation.ts'
import { speculation, sentence, prefixReuse, pageTable, schedule } from '../src/experiments.ts'

test('all attention layouts reserve the expected cache across GPU shards', () => {
  for (const model of models.keys()) {
    const s = { ...preset(initial, model), cards: 2, cpu: 3, batch: 4, kvBits: 8 }
    const values = { MHA: 256 * models[model].heads, GQA: 256 * models[model].groups, MQA: 256, MLA: 576 }
    for (const [name, width] of Object.entries(values)) {
      const config = { ...s, ...attentionSettings(s, name) }
      assert.equal(attentionName(config), name)
      const size = measure(config)
      assert.equal(size.kvPerToken, width * (s.layers - s.cpu))
      assert.equal(size.kv * gib, size.kvPerToken * s.batch * s.context)
      assert.equal(
        size.shards.reduce((total, card) => total + card.cache, 0),
        size.kv,
      )
      assert.equal(measure({ ...config, window: 6 }).kv * gib, size.kvPerToken * s.batch * 6)
      assert.equal(attentionName(preset(config, model)), 'GQA')
    }
  }
})
test('packed weight estimates include metadata and sum across GPU and host', () => {
  const expected = { Q4_K: 144, Q5_K: 176, Q6_K: 210, Q8_0: 272 }
  for (const { name, bytes } of ggufTypes) {
    const bits = bytes / 32
    assert.equal(bitsLabel(bits), name)
    const { weights, host, total } = measure({ ...initial, bits, cpu: 4, cache: 32 })
    assert.equal((weights + host) * gib, (total / 256) * expected[name])
  }
})
test('the expert diagram follows the same routes as playback', () => {
  const s = { ...initial, active: 16 }
  const frames = trace(s, 0).frames.filter((frame) => frame.stage === 'compute')
  assert.equal(frames.length, 8)
  for (const frame of frames) {
    const selected = routeForToken(s, frame.pass, 1)
    assert.equal(new Set(selected).size, s.active)
    assert.deepEqual(frame.routes[0].selected, selected)
  }
})
test('prefix caching only reuses complete matching blocks', () => {
  for (const block of [1, 2, 4])
    for (let match = 0; match <= 8; match++) {
      const count = prefixReuse(match, block)
      assert.equal(count % block, 0)
      assert.ok(count <= match && count + block > match)
    }
})
test('paged allocations grow on demand without moving earlier blocks', () => {
  for (const block of [2, 4, 8]) {
    let previous = []
    for (let tokens = 1; tokens <= 16; tokens++) {
      const { pages, reserved, unused } = pageTable(tokens, block, true)
      assert.deepEqual(pages.slice(0, previous.length), previous)
      assert.equal(new Set(pages).size, pages.length)
      assert.ok(pages.every((id) => id >= 0 && id < 8))
      assert.equal(reserved, tokens + unused)
      assert.ok(unused >= 0 && unused < block)
      assert.equal(pageTable(tokens, block, false).reserved, 16)
      previous = pages
    }
  }
})
test('greedy verification preserves the target output after a correction or bonus', () => {
  for (const depth of [2, 3, 4])
    for (const miss of [0, 1, depth]) {
      const rounds = speculation(depth, miss)
      assert.equal(rounds[0].accepted, miss)
      const output = []
      for (const round of rounds) {
        assert.equal(round.offset, output.length)
        output.push(...round.draft.slice(0, round.accepted))
        if (round.extra) output.push(round.extra)
        assert.equal(round.end, output.length)
      }
      assert.deepEqual(output, sentence)
    }
})
test('continuous scheduling refills free slots without overlapping requests', () => {
  for (const slots of [2, 3, 4]) {
    const fixed = schedule(slots, false)
    const live = schedule(slots, true)
    assert.ok(live.ticks < fixed.ticks)
    assert.equal(fixed.jobs[slots].start, 6)
    assert.equal(live.jobs[slots].start, 2)
    for (const { jobs } of [fixed, live]) {
      const ends = Array(slots).fill(0)
      for (const job of jobs) {
        assert.ok(ends[job.lane] <= job.start)
        assert.equal(job.end - job.start, job.length)
        ends[job.lane] = job.end
      }
    }
  }
})
