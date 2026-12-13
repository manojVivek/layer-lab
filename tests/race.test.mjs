import { test } from 'node:test'
import assert from 'node:assert/strict'
import { bankLesson, configure, devices, initial, preset, thinking } from '../src/simulation.ts'
import { challenger, racePlan, snapshot } from '../src/raceTiming.ts'

const close = (actual, expected) =>
  assert.ok(Math.abs(actual - expected) < 1e-6, actual + ' differs from ' + expected)
test('elapsed time and output position synchronize different parts of the race', () => {
  const a = racePlan(initial, bankLesson)
  const b = racePlan(challenger(initial), bankLesson)
  assert.notEqual(a.s.gpu, b.s.gpu)
  assert.deepEqual(a.run.prompt, b.run.prompt)
  assert.deepEqual(a.run.words, b.run.words)
  assert.ok(!a.report.layout.exceeds && !b.report.layout.exceeds)
  assert.ok(b.intervals.some((i) => i.resource === 'Experts'))
  assert.equal(snapshot(a, a.report.ttft, false).count, 1)
  assert.equal(snapshot(b, a.report.ttft, false).count, 0)
  assert.equal(snapshot(b, 1, true).time, b.report.ttft)
  assert.equal(snapshot(b, 1, true).count, 1)
  assert.equal(snapshot(a, b.report.time, false).time, a.report.time)
  assert.equal(snapshot(b, 0, false).costs.GPU, 0)
})

test('warm timelines account for all Hardware costs and respect per-device averages', () => {
  for (const s of [
    initial,
    challenger(initial),
    configure(initial, { gpu: devices.findIndex((d) => d.unified), variant: 'MLX 4-bit' }),
    {
      ...initial,
      cpu: 10,
      cards: 2,
      cache: 64,
      backing: 'SSD',
      batch: 2,
      prefix: 2048,
      effort: 'Med',
      mtp: true,
    },
    { ...preset(initial, 2), cards: 4, cpu: 3, limit: 1 },
  ]) {
    const plan = racePlan(s, bankLesson)
    const { report, intervals, arrivals } = plan
    const state = snapshot(plan, report.time, false)
    assert.equal(arrivals.length, s.limit)
    assert.equal(arrivals[0], report.ttft)
    assert.equal(arrivals.at(-1), report.time)
    assert.ok(state.done)
    assert.equal(state.current, undefined)
    assert.equal(intervals[0].start, 0)
    assert.ok(intervals.every((x, i) => x.end > x.start && (!i || intervals[i - 1].end === x.start)))
    for (const c of report.costs) close(state.costs[c.name], c.ms)
    close(state.rate, report.rate)
    close(state.bandwidth, report.bandwidth / s.cards)
    close(state.utilization, report.computeShare * 100)
  }
})

test('hidden reasoning delays output and verified tokens can arrive together', () => {
  const s = { ...initial, effort: 'High', mtp: true, draft: 3 }
  const plan = racePlan(s, bankLesson)
  const { arrivals, report } = plan
  assert.equal(snapshot(plan, report.passes[thinking(s) - 1].end, false).count, 0)
  assert.equal(arrivals[1], arrivals[2])
  assert.equal(snapshot(plan, arrivals[1], false).count, 3)
  assert.equal(snapshot(plan, 2, true).count, 2)
  assert.equal(snapshot(plan, 3, true).time, snapshot(plan, 2, true).time)
  assert.equal(snapshot(plan, s.limit, true).count, s.limit)
})

test('an infeasible setup is flagged without silently changing settings', () => {
  const s = { ...initial, bits: 16 }
  const plan = racePlan(s, bankLesson)
  assert.ok(plan.report.layout.exceeds)
  assert.equal(plan.s.bits, 16)
  assert.equal(plan.s.cache, initial.experts)
})
