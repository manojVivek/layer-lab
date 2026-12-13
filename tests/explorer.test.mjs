import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  attentionSettings,
  attentionName,
  measure,
  initial,
  ggufTypes,
  models,
  devices,
  preset,
  routeForToken,
  trace,
  bitsLabel,
  gib,
} from '../src/simulation.ts'
import { estimate } from '../src/performance.ts'
import { speculation, sentence, prefixReuse, pageTable, schedule } from '../src/experiments.ts'

test('all attention layouts reserve the expected cache across GPU shards', () => {
  for (const model of models.keys()) {
    const s = { ...preset(initial, model), cards: 2, cpu: 3, batch: 4, kvBits: 8 }
    const { heads, groups, hybrid } = models[model]
    const pair = hybrid ? 512 : 256
    const values = { MHA: pair * heads, GQA: pair * groups, MQA: pair, MLA: 576 }
    for (const [name, width] of Object.entries(values)) {
      const config = { ...s, ...attentionSettings(s, name) }
      assert.equal(attentionName(config), name)
      const size = measure(config)
      assert.equal(size.kvPerToken, width * (hybrid ? 9 : s.layers - s.cpu))
      assert.equal(size.kv * gib, size.kvPerToken * s.batch * s.context)
      assert.equal(
        size.shards.reduce((total, card) => total + card.cache, 0),
        size.gpu.cache,
      )
      assert.equal(measure({ ...config, window: 6 }).kv * gib, size.kvPerToken * s.batch * 6)
      assert.equal(attentionName(preset(config, model)), 'GQA')
    }
  }
})
const qwen4 = preset(
  initial,
  models.findIndex((m) => m.name === 'Qwen4-35B-A3B'),
)
const rtx5060Ti = devices.findIndex((d) => d.name === 'RTX 5060 Ti')

test('the default matches the complete Qwen4 preset after switching models', () => {
  assert.equal(models[initial.model].name, 'Qwen4-35B-A3B')
  assert.deepEqual(initial, qwen4)
  const previous = preset(initial, 0)
  assert.equal(models[previous.model].name, 'Qwen3-30B-A3B')
  assert.deepEqual(preset(previous, initial.model), initial)
})

test('Qwen4 separates routed experts, shared weights, token KV and fixed state', () => {
  const s = qwen4
  const { total, active, gpu, ngram, weights, ffn } = measure(s)
  assert.deepEqual([s.layers, s.experts, s.active, s.cache], [40, 256, 8, 256])
  assert.equal(Math.round(total / 1e9), 35)
  assert.equal(Math.round(active / 1e9), 3)
  assert.equal(ngram * gib, 20_480_458_752 / 2)
  assert.equal(measure({ ...s, mtp: true }).weights, weights + 858_624_768 / 2 / gib)
  assert.equal(measure({ ...s, cache: 8 }).host * gib, (40 * (256 - 8) * ffn) / 2)
  assert.deepEqual([gpu.kvLayers, gpu.linear, gpu.kvPerToken], [10, 30, 20480])
  assert.equal(gpu.state * gib, 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2))
  const longer = measure({ ...s, context: s.context * 2 }).gpu
  assert.equal(longer.state, gpu.state)
  assert.equal(longer.kv, gpu.kv * 2)
  assert.equal(longer.index, gpu.index * 2)
})

test('RTX 5060 Ti 16 GB shows Qwen4 overflow and offload at default INT4 settings', () => {
  const s = { ...qwen4, gpu: rtx5060Ti }
  const before = measure(s)
  assert.equal(before.device.bandwidth, 448)
  assert.equal(before.totalMemory, 16)
  assert.equal(before.exceeds, true)
  const fit = { ...s, cpu: 4 }
  const report = estimate(fit, trace(fit, 0))
  const after = report.layout
  assert.equal(after.exceeds, false)
  assert.equal(after.weights + after.host, before.weights)
  assert.equal(report.residentRAM, after.host + after.ngram)
  assert.equal(report.cpuCache + after.gpu.cache, before.gpu.cache)
  assert.ok(Number.isFinite(report.rate) && report.rate > 0)
  const split = measure({ ...s, cards: 4, cpu: 1 })
  assert.equal(
    split.shards.reduce((sum, card) => sum + card.peak, 0),
    split.used,
  )
  const firstOnly = measure({ ...s, cpu: 39 })
  assert.equal(firstOnly.kv, 0)
  assert.ok(firstOnly.gpu.cache > 0)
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
