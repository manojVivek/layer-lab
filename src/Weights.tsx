import { useState } from 'react'
import { ArrowDown, Cpu, Database, HardDrive, MemoryStick } from 'lucide-react'
import { downloadSize, tableParams, draftParams } from './checkpoints'
import { useLevel } from './Detail'
import { formatName, gib, measure, size, type Settings } from './simulation'
import './weights.css'

const colors = ['#9984ed', '#7caff4', '#43c2a0', '#ff9a5c', '#b7bfce']
const billions = (n: number) => (n / 1e9).toFixed(2) + 'B'

function Strip({ values, scale, focus = -1 }: { values: number[]; scale: number; focus?: number }) {
  return (
    <div className="weight-strip" aria-hidden="true">
      {values.map((v, i) => (
        <i
          key={i}
          style={{
            width: (100 * v) / scale + '%',
            background: colors[i],
            opacity: focus < 0 || focus === i ? 1 : 0.25,
          }}
        />
      ))}
    </div>
  )
}

export function Weights({ s }: { s: Settings }) {
  const level = useLevel()
  const [focus, setFocus] = useState(-1)
  const {
    file,
    ffn,
    unified,
    used,
    weights,
    host,
    draft,
    draftWeights,
    ngram,
    total,
    device,
    totalMemory,
    exceeds,
    largest,
    expertBytes,
    tableRAM,
    cpu,
  } = measure(s)
  const routed = (expertBytes * s.layers * s.experts) / gib
  const core = weights + host - draftWeights
  const all = core + ngram + draft
  const count = total + (ngram ? tableParams + draftParams : 0)
  const rows = [
    {
      name: 'Routed experts',
      n: s.experts * ffn * s.layers,
      v: routed,
      info:
        'The router picks ' +
        s.active +
        ' of ' +
        s.experts +
        ' networks per layer. All the others still need storage.',
    },
    {
      name: s.experts ? 'Other core weights' : 'Model weights',
      n: total - s.experts * ffn * s.layers,
      v: core - routed,
      info: 'Includes the input embeddings, attention, output head and shared computations.',
    },
    {
      name: 'N-gram table',
      n: tableParams,
      v: ngram,
      info:
        'Layer 2 looks up patterns of two or three tokens. ' +
        (s.tableOnDisk
          ? 'The table stays on SSD. Page caching and lookup time depend on your system.'
          : 'Switch the table to SSD to free ' + size(ngram) + ' of memory.'),
    },
    {
      name: 'MTP draft layer',
      n: draftParams,
      v: draft,
      info:
        'This layer proposes extra tokens. ' +
        (s.mtp ? 'Its weights are loaded.' : 'It stays on disk until you enable multi-token prediction.'),
    },
  ]
  const evicted = (expertBytes * (s.experts - s.cache) * (s.layers - s.cpu)) / gib
  const local = (routed * (s.layers - s.cpu)) / s.layers - evicted
  const limit = Math.max(totalMemory, used)
  const extra = used - weights - (unified ? tableRAM : 0)
  const remaining = totalMemory - used
  const ram = (s.backing === 'RAM' ? host : 0) + cpu.cache + tableRAM
  return (
    <div className="weight-view">
      <div className="row file-head">
        <h2>{formatName(s)}</h2>
        {file ? (
          <a href={file.url} target="_blank" rel="noreferrer">
            {downloadSize(file.download)} download ↗
          </a>
        ) : (
          <small>Custom estimate</small>
        )}
      </div>
      <div className="row parameter-total">
        <strong>{billions(count)} parameters</strong>
        <small>{ngram ? 'Text + optional draft' : 'Text model'}</small>
      </div>
      <Strip values={rows.map((r) => (r.v ? r.n : 0))} scale={count} focus={focus} />
      {ngram > 0 && (
        <p className="weight-note">
          {billions(total)} in the language model, plus the lookup table and draft layer.
        </p>
      )}
      <div className="part-rows">
        {rows.map(
          ({ name, n, v }, i) =>
            v > 0 && (
              <button key={name} aria-pressed={focus === i} onClick={() => setFocus(focus === i ? -1 : i)}>
                <span>
                  <i style={{ background: colors[i] }} />
                  {name}
                </span>
                <small>{billions(n)}</small>
                <div className="bits-gauge">
                  <i
                    style={{
                      background: colors[i],
                      width: Math.min(100, (100 * v * gib * 8) / n / 16) + '%',
                    }}
                  />
                </div>
                <small>{((v * gib * 8) / n).toFixed(2)} bit</small>
                <b>{size(v)}</b>
              </button>
            ),
        )}
      </div>
      <p className={'weight-hint' + (focus < 0 ? ' idle' : '')}>
        {focus < 0
          ? level === 0
            ? 'Fewer bits make each number smaller to store. Tap a row to learn more.'
            : 'Bars show average bits per weight out of 16. Select a row to trace it.'
          : rows[focus].info}
      </p>
      <div className="row weight-heading">
        <HardDrive /> Packed text weights <b>{size(all)}</b>
      </div>
      <Strip values={rows.map((r) => r.v)} scale={all} focus={focus} />
      {file && !!file.vision && (
        <small className="weight-note">
          The download also includes {size(file.vision / gib)} for vision, unused here.
        </small>
      )}
      {file?.vision && !unified ? (
        <small className="weight-note">
          {' '}
          MLX is shown as a storage estimate on this hardware. For CUDA, choose GGUF.
        </small>
      ) : null}
      <div className="where">
        <ArrowDown size={16} /> {device.name} · {unified ? 'one pool' : 'separate memory'}
      </div>
      <div className="weight-pools">
        <section>
          <div className="row weight-heading">
            <Cpu />
            {unified ? 'CPU + GPU' : s.cards > 1 ? s.cards + ' GPUs' : 'GPU · VRAM'}
            <b>
              {size(used)} / {totalMemory} GiB
            </b>
          </div>
          <Strip
            values={[local, weights - local - draftWeights, unified ? tableRAM : 0, draftWeights, extra]}
            scale={limit}
            focus={focus}
          />
          <small>
            {size(weights)} loaded{unified && tableRAM > 0 ? ' + ' + size(tableRAM) + ' table' : ''} ·{' '}
            {size(extra)} cache & runtime
          </small>
        </section>
        {!unified && (
          <section>
            <div className="row weight-heading">
              <MemoryStick />
              System RAM<b>{size(ram)}</b>
            </div>
            <Strip
              values={[
                s.backing === 'RAM' ? routed - local : 0,
                s.backing === 'RAM' ? host - routed + local : 0,
                tableRAM,
                0,
                cpu.cache,
              ]}
              scale={Math.max(ram, limit)}
              focus={focus}
            />
            <small>
              {tableRAM ? 'N-gram table' : ngram ? 'Table on SSD' : host ? 'Offloaded weights' : 'No offload'}
              {ngram > 0 && s.backing === 'RAM' && host > 0 ? ' + offloaded weights' : ''}
              {s.backing === 'SSD' ? ' · streaming buffer excluded' : ''}
            </small>
          </section>
        )}
      </div>
      <div className={exceeds ? 'fit-state too-big' : 'fit-state'}>
        {exceeds
          ? (unified ? 'Shared pool' : 'GPU ' + (largest.id + 1)) +
            ' needs ' +
            size(largest.peak - device.memory) +
            ' more'
          : size(remaining) + ' free' + (unified ? ' before macOS and apps' : ' in VRAM')}
      </div>
      {ngram > 0 && s.tableOnDisk && (
        <small>
          <Database size={12} /> {size(ngram)} lookup table stays on SSD
        </small>
      )}
      {level >= 2 && (
        <p className="weight-note">
          Effective bits include packing overhead.{' '}
          {file ? 'Layer placement uses group averages from file headers. ' : ''}Downloads use decimal GB.
          Memory uses 2³⁰ bytes per GiB.
        </p>
      )}
    </div>
  )
}
