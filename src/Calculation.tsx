import { useState } from 'react'
import { Dialog, Segments } from './Controls'
import { distribution, sampleLogits, sampleDraw, type Settings } from './simulation'
import { channels, type ExampleLayer } from './journey'

function Strip({ values, channel, set }: { values: number[]; channel: number; set: (n: number) => void }) {
  return (
    <div className="math-strip">
      {values.map((v, i) => (
        <button
          key={i}
          aria-label={'Channel ' + (i + 1) + ' value ' + v.toFixed(4)}
          aria-pressed={channel === i}
          onClick={() => set(i)}
          style={{
            backgroundColor:
              (v < 0 ? 'rgba(147,120,238,' : 'rgba(64,197,178,') +
              Math.min(0.9, 0.14 + 0.75 * Math.abs(v)) +
              ')',
          }}
        >
          {v.toFixed(2)}
        </button>
      ))}
    </div>
  )
}

export function Calculation({
  a,
  words,
  step,
  layer,
  s,
  lesson,
  offset,
  close,
}: {
  a: ExampleLayer
  words: string[]
  step: number
  layer: number
  s: Settings
  lesson: number
  offset: number
  close: () => void
}) {
  const [mode, setMode] = useState(step === 5 ? 'Sampling' : step >= 3 ? 'Residual' : 'Attention')
  const bank = words.at(-1) === 'bank' && layer === 1
  const [channel, setChannel] = useState(bank && words[3] === 'savings' ? 1 : 0)
  const [key, setKey] = useState(bank ? 3 : words.length - 1)
  const strip = (values: number[]) => <Strip values={values} channel={channel} set={setChannel} />
  const scores = distribution(s, lesson, offset)
  const draw = sampleDraw(offset)
  const products = a.q.map((v, i) => v * a.keys[key][i])
  const sum = products.reduce((p, v) => p + v, 0)
  const tabs = ['Attention', 'Residual', 'Sampling']
  return (
    <Dialog title="Inside the calculation" close={close}>
      <div className="math-view">
        <Segments label="Worked example" options={tabs} value={mode} onChange={setMode} />
        {mode === 'Attention' ? (
          <>
            <p>
              One illustrative head at layer {layer}. Tap a position to compare its key with the query from “
              {words.at(-1)}”.
            </p>
            {bank && (
              <p>
                Here the first two value channels stand for water and money. We assigned these features by
                hand. The query matches the clue flag in the key. A large weight changes the representation
                only when the value carries information.
              </p>
            )}
            <div className="math-pieces">
              {words.map((w, i) => (
                <button key={i} aria-pressed={key === i} onClick={() => setKey(i)}>
                  {w}
                </button>
              ))}
            </div>
            <h3>Query × key for “{words[key]}”</h3>
            {strip(a.q)}
            {strip(a.keys[key])}
            <small>Multiply each pair</small>
            {strip(products)}
            <code>
              Σ = {sum.toFixed(3)} · divide by √{channels} → {a.scores[key].toFixed(3)}
              {key === a.blockedIndex && ' → masked to −∞'}
            </code>
            <h3>Softmax → weighted values</h3>
            <small>Tap a cell to follow one channel. The last column sums to the blended value.</small>
            <div className="math-list">
              <div>
                <span>Piece</span>
                <span>Score</span>
                <span>Weight</span>
                <span>V[{channel}]</span>
                <span>α × V</span>
              </div>
              {words.map((w, i) => (
                <button key={i} onClick={() => setKey(i)} aria-pressed={key === i}>
                  <span>{w}</span>
                  <span>{i === a.blockedIndex ? '−∞' : a.scores[i].toFixed(2)}</span>
                  <span
                    style={{
                      background:
                        'linear-gradient(to right,#d9d1fc ' + a.weights[i] * 100 + '%,transparent 0)',
                    }}
                  >
                    {(a.weights[i] * 100).toFixed(1)}%
                  </span>
                  <span>{a.values[i][channel].toFixed(2)}</span>
                  <span>{(a.weights[i] * a.values[i][channel]).toFixed(3)}</span>
                </button>
              ))}
            </div>
            {strip(a.mixed)}
            <code>
              Σ αᵢVᵢ[{channel}] = {a.mixed[channel].toFixed(4)}
            </code>
          </>
        ) : mode === 'Residual' ? (
          <>
            <p>
              Layer {layer} · Tap a cell to track one channel through both additions. Colors show the sign and
              strength of each number.
            </p>
            <h3>Input + attention</h3>
            {strip(a.input)}
            {strip(a.mixed)}
            <small>First residual</small>
            {strip(a.residual)}
            <code>
              {a.input[channel].toFixed(3)} + ({a.mixed[channel].toFixed(3)}) ≈{' '}
              {a.residual[channel].toFixed(3)}
            </code>
            <h3>{s.experts ? 'Expert outputs' : 'Feed-forward output'}</h3>
            {a.branches.map((v, i) => (
              <div key={i}>
                {s.experts > 0 && <small>Expert {a.selected[i] + 1}</small>}
                {strip(v)}
              </div>
            ))}
            {s.experts > 0 && (
              <>
                <small>Mean update · equal weights in this example</small>
                {strip(a.update)}
              </>
            )}
            <h3>First residual + update</h3>
            {strip(a.output)}
            <code>
              {a.residual[channel].toFixed(3)} + ({a.update[channel].toFixed(3)}) ≈{' '}
              {a.output[channel].toFixed(3)}
            </code>
          </>
        ) : (
          <>
            <p>
              The output head normally scores a vocabulary. Here five supplied scores let you see how each
              sampling control works.
            </p>
            <code>
              T = {s.temperature} · k = {s.topK} · p = {s.topP}
            </code>
            <div className="math-list">
              <div>
                <span>Piece</span>
                <span>Logit</span>
                <span>÷ T</span>
                <span>Top-k</span>
                <span>Final</span>
              </div>
              {scores.map(({ word, probability }, i) => (
                <div key={i}>
                  <span>{word}</span>
                  <span>{sampleLogits[i]}</span>
                  <span>{(sampleLogits[i] / s.temperature).toFixed(2)}</span>
                  <span>{i < s.topK ? '✓' : '×'}</span>
                  <span>{(probability * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
            <p>
              Keep the smallest leading group that reaches top-p after top-k, then rescale its probabilities
              to sum to one.
            </p>
            <h3>Draw from the remaining pieces</h3>
            <div className="math-sample">
              {scores.map(({ word, probability }, i) => (
                <span
                  key={i}
                  title={word}
                  style={{
                    width: probability * 100 + '%',
                    background: ['#b5d7ff', '#b6ecdf', '#d5cbff', '#ffd5a2', '#ffd4df'][i],
                  }}
                >
                  {probability > 0.14 ? word : ''}
                </span>
              ))}
              <b style={{ left: draw * 100 + '%' }} />
            </div>
            <code>
              Fixed draw {draw} →{' '}
              {
                scores.find((_, i) => scores.slice(0, i + 1).reduce((t, c) => t + c.probability, 0) >= draw)
                  ?.word
              }
            </code>
          </>
        )}
        <p>
          The six-channel example uses RMS normalization, one attention head and tanh feed-forward networks.
          The selected preset sets the layer count and routing. The example omits positional encoding and uses
          separate sample logits.
        </p>
      </div>
    </Dialog>
  )
}
