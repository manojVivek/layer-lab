import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  measure,
  configure,
  trace,
  transfer,
  devices,
  models,
  preset,
  initial,
  gib,
} from '../src/simulation.ts'
import { checkpoints, backbone, tableParams, draftParams } from '../src/checkpoints.ts'
import { estimate } from '../src/performance.ts'

const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-7, a + ' vs ' + b)
const qwen = preset(
  initial,
  models.findIndex((m) => m.name === 'Qwen4-35B-A3B'),
)
const mac = devices.findIndex((d) => d.name === 'M4 Max')
const rtx = devices.findIndex((d) => d.name === 'RTX 5060 Ti')
test('download sizes, core and optional components agree with the checkpoint headers', () => {
  assert.equal(backbone + tableParams + draftParams, 56_376_690_560)
  assert.deepEqual(
    checkpoints.map((c) => (c.download / 1e9).toFixed(1)),
    ['35.5', '30.9', '35.2', '36.2', '43.2', '52.2'],
  )
  for (const file of checkpoints) {
    const s = configure(qwen, { variant: file.name })
    const layout = measure(s)
    assert.equal(layout.total, backbone)
    const text = layout.weights * gib
    assert.equal(text, file.embed + file.head + file.routed + file.rest)
    const full = measure({ ...s, mtp: true })
    assert.equal((full.weights + full.ngram) * gib, text + file.table + file.draft)
    const headersAndExtras = file.download - file.vision - text - file.table - file.draft
    assert.equal(headersAndExtras, file.vision ? 21_151_794 : 11_006_752)
    const split = { ...s, cards: 4, cpu: 7, cache: 17 }
    const l = measure(split)
    close(l.weights + l.host, layout.weights)
    close(
      l.shards.reduce((sum, c) => sum + c.peak, 0),
      l.used,
    )
    close(transfer(split, 8).bytes, (file.routed * 8) / (40 * 256))
  }
})
test('M4 Max shares one pool and a single disk load, with the table optionally on SSD', () => {
  const s = configure(
    { ...qwen, cache: 16, cpu: 3, cards: 2, backing: 'SSD' },
    { gpu: mac, variant: 'MLX 4-bit' },
  )
  assert.deepEqual([s.cards, s.cache, s.cpu, s.backing], [1, 256, 0, 'RAM'])
  const report = estimate(s, trace(s, 0))
  const l = report.layout
  assert.deepEqual(
    [l.device.bandwidth, l.totalMemory, l.exceeds, report.uploadMs, report.crossings],
    [546, 64, false, 0, 0],
  )
  close(l.weights + l.tableRAM + l.gpu.cache + l.activation + 0.75, l.used)
  close(
    l.parts.reduce((sum, p) => sum + p.value, 0),
    l.used,
  )
  close(l.used, l.shards[0].peak)
  close(report.diskMs, ((l.weights + l.tableRAM) * gib) / (s.disk * 1e6))
  const disk = configure(s, { tableOnDisk: true })
  const streamed = estimate(disk, trace(disk, 0))
  close(l.used - streamed.layout.used, l.ngram)
  assert.equal(streamed.residentRAM, 0)
  assert.ok(!trace(s, 0).frames.some((f) => ['transfer', 'handoff', 'fetch'].includes(f.stage)))
  const pc = configure(s, { gpu: rtx })
  assert.equal(pc.variant, 'MLX 4-bit')
  assert.equal(measure(pc).exceeds, true)
  close(measure(pc).used, streamed.layout.used)
})
test('switching files retains hardware and runtime knobs, custom geometry clears file sizes', () => {
  const s = configure({ ...qwen, gpu: rtx, active: 4, batch: 3, cpu: 5 }, { variant: 'UD-Q4_K_XL' })
  assert.deepEqual([s.gpu, s.active, s.batch, s.cpu], [rtx, 4, 3, 5])
  assert.equal(configure(s, { bits: 16 }).variant, '')
  assert.equal(configure(s, { width: 4096 }).variant, '')
  assert.equal(preset(s, 1).variant, '')
  const custom = configure(s, { layers: 17 })
  assert.equal(configure(custom, { variant: 'UD-Q5_K_XL' }).layers, 40)
  const small = configure(s, { variant: 'UD-Q3_K_XL' })
  assert.ok(measure(small).used < measure(s).used)
})
