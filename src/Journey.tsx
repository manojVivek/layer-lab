import { Calculation } from './Calculation'
import { useMemo, useState, useEffect, type ReactNode, type CSSProperties } from 'react'
import { ArrowLeft, ArrowRight, Pencil } from 'lucide-react'
import { useLevel } from './Detail'
import {
  indices,
  models,
  distribution,
  sampleLogits,
  sampleDraw,
  thinking,
  transfer,
  layerDevice,
  type Run,
  type Settings,
  type Frame,
} from './simulation'
import { embedding, tokenId, piece, decode, journeyData, stops, stopFor, type ExampleLayer } from './journey'
import './journey.css'
import { BankAttention } from './BankAttention'

const blue = '#b6d8ff',
  lilac = '#cfc5ff',
  mint = '#96e4ce',
  orange = '#ffae78',
  gray = '#e9eaf2',
  ink = '#343343'
const center = (i: number, n: number) => 300 + (i - (n - 1) / 2) * Math.min(110, 554 / n)
const fmt = (x: number) => x.toFixed(2)
function Label({
  x = 300,
  y,
  children,
  mono = false,
}: {
  x?: number
  y: number
  children: ReactNode
  mono?: boolean
}) {
  return (
    <text x={x} y={y} className={mono ? 'j-number' : 'j-label'}>
      {children}
    </text>
  )
}
function Chip({
  x,
  y,
  w = 98,
  color = blue,
  children,
  focus = false,
}: {
  x: number
  y: number
  w?: number
  color?: string
  children: ReactNode
  focus?: boolean
}) {
  return (
    <g transform={`translate(${x - w / 2},${y - 19})`}>
      <rect width={w} height="40" y="3" rx="8" fill={ink} />
      <rect
        width={w}
        height="38"
        rx="8"
        fill={color}
        stroke={focus ? '#ce4f12' : ink}
        strokeWidth={focus ? 3 : 1.4}
      />
      <Label x={w / 2} y={25}>
        {children}
      </Label>
    </g>
  )
}
function Link({
  x,
  y,
  to = x,
  end,
  strong = 1,
}: {
  x: number
  y: number
  to?: number
  end: number
  strong?: number
}) {
  const mid = (y + end) / 2
  const d = `M${x} ${y} C${x} ${mid} ${to} ${mid} ${to} ${end}`
  return (
    <g>
      <path d={d} fill="none" stroke="#a09ab8" strokeWidth={1.5 + strong} />
      <path className="j-flow" d={d} fill="none" stroke="#f46923" strokeWidth={2 + strong} />
    </g>
  )
}
function Vector({
  x = 300,
  y,
  values,
  w = 312,
  h = 33,
  numeric = false,
}: {
  x?: number
  y: number
  values: number[]
  w?: number
  h?: number
  numeric?: boolean
}) {
  const pitch = w / values.length
  const level = useLevel()
  if (level === 0)
    return (
      <g>
        {values.map((v, i) => (
          <circle
            className="j-arrive"
            key={i}
            cx={x - w / 2 + (i + 0.5) * pitch}
            cy={y}
            r={Math.min(pitch, h) * (0.22 + 0.25 * Math.min(1, Math.abs(v)))}
            fill={v < 0 ? '#a990ee' : '#5acdb7'}
            stroke={ink}
          />
        ))}
      </g>
    )
  return (
    <g transform={`translate(${x - w / 2},${y - h / 2})`}>
      {values.map((v, i) => (
        <g transform={`translate(${pitch * i},0)`} key={i}>
          <title>
            Channel {i + 1} · {v.toFixed(5)}
          </title>
          <rect width={pitch - 2} height={h} rx={Math.min(5, pitch / 5)} fill="#fff" />
          <rect
            className="j-arrive"
            style={{ animationDelay: i * 45 + 'ms' }}
            width={pitch - 2}
            height={h}
            rx={Math.min(5, pitch / 5)}
            fill={v < 0 ? '#9378ee' : '#40c5b2'}
            fillOpacity={0.16 + 0.8 * Math.min(Math.abs(v), 1)}
            stroke={v < 0 ? '#7f6ac2' : '#398b81'}
            strokeWidth="1"
          />
          {numeric && (
            <text x={pitch / 2 - 1} y={h / 2 + 5} className="j-num">
              {fmt(v)}
            </text>
          )}
        </g>
      ))}
    </g>
  )
}
function Split({
  words,
  focus,
  lookup,
  pick,
}: {
  words: string[]
  focus: number
  lookup: boolean
  pick: (v: number) => void
}) {
  const level = useLevel()
  const word = words[focus]
  const n = words.length
  const message = decode(words).trim()
  const id = tokenId(word)
  const row = embedding(word)
  const x = center(focus, n)
  return (
    <>
      {!lookup && (
        <>
          <Chip x={300} y={32} w={Math.max(190, message.length * 11 + 50)} color="#fff">
            {message}
          </Chip>
          {words.map((_, i) => (
            <Link key={i} x={300} to={center(i, n)} y={54} end={99} />
          ))}
        </>
      )}
      {lookup && (
        <Label y={24}>
          {level === 0
            ? 'Each piece has its own pattern'
            : level === 1
              ? 'One row per token ID'
              : 'Embedding table · sample rows'}
        </Label>
      )}
      {words.map((token, i) => {
        const xx = center(i, n),
          cy = lookup ? 66 : 116
        const selected = i === focus
        return (
          <g
            key={i}
            className={lookup ? 'j-touch' : 'j-touch j-spread'}
            style={{ '--offset': 300 - xx + 'px' } as CSSProperties}
            aria-pressed={selected}
            role="button"
            aria-label={'Follow ' + token}
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                pick(i)
              }
            }}
            onClick={() => pick(i)}
          >
            <Link x={xx} y={cy + 20} end={cy + 66} />
            <Chip x={xx} y={cy} w={104} color={selected ? orange : blue} focus={selected}>
              {level > 1 ? piece(token).replace(' ', '·') : token}
            </Chip>
            {level > 0 ? (
              <Label x={xx} y={cy + 86} mono>
                {tokenId(token) ?? 'extra'}
              </Label>
            ) : (
              <Vector x={xx} y={cy + 80} values={embedding(token)} w={91} h={22} />
            )}
            {lookup && level > 0 && (
              <>
                <Link x={xx} y={cy + 96} end={cy + 125} />
                <Vector x={xx} y={cy + 136} values={embedding(token)} w={94} h={28} />
              </>
            )}
          </g>
        )
      })}
      {lookup ? (
        <>
          <Link x={x} y={level ? 218 : 158} to={300} end={260} strong={3} />
          <Vector values={row} y={275} w={level > 1 ? 430 : 332} h={41} numeric={level > 1} />
          <Label y={324}>
            {level === 0
              ? 'Pattern for “' + word + '”'
              : id === undefined
                ? 'Illustrative reasoning vector'
                : 'Row ' + id + ' · “' + word + '”'}
          </Label>
        </>
      ) : (
        <>
          <Link x={x} y={218} to={300} end={260} strong={2} />
          <Chip x={300} y={282} w={270} color={orange}>
            {level === 0 ? 'Follow “' + word + '”' : '“' + word + '”  →  ID ' + id}
          </Chip>
        </>
      )}
    </>
  )
}

function Project({ a, word }: { a: ExampleLayer; word: string }) {
  const level = useLevel()
  const vectors = [a.q, a.keys.at(-1)!, a.values.at(-1)!]
  const labels = level ? ['Query', 'Key', 'Value'] : ['Find', 'Match', 'Carry']
  return (
    <>
      <Label y={23}>
        {level ? 'Input vector' : 'Pattern'} · “{word}”
      </Label>
      <Vector values={a.input} y={59} w={378} numeric={level >= 2} />
      {vectors.map((v, i) => {
        const x = 105 + 195 * i
        return (
          <g key={i}>
            <Link x={300} y={77} to={x} end={134} />
            <Chip x={x} y={151} color={[orange, blue, mint][i]} w={135}>
              {labels[i]}
            </Chip>
            <Link x={x} y={174} end={216} />
            <Vector x={x} y={226} w={161} h={32} values={v} />
            {level >= 2 && (
              <Label x={x} y={274} mono>
                {['Wq', 'Wk', 'Wv'][i]} · 6 × 6
              </Label>
            )}
          </g>
        )
      })}
      <Label y={316}>{level ? 'Three views of the same input' : 'One pattern, three jobs'}</Label>
    </>
  )
}
function Attention({ a, words, cache }: { a: ExampleLayer; words: string[]; cache: boolean }) {
  const level = useLevel()
  const n = words.length
  const count = Math.min(6, n)
  const start = n - count
  const focus = words.at(-1)
  const pct = (v: number) => (100 * v).toFixed(level >= 2 ? 1 : 0) + '%'
  return (
    <>
      <Label y={24}>
        {cache
          ? level === 0
            ? 'Remember each piece'
            : 'Store a key and value for each piece'
          : level === 0
            ? 'Which pieces help “' + focus + '”?'
            : 'Query from “' + focus + '”'}
      </Label>
      {!cache && <Vector values={a.q} y={57} numeric={level >= 2} w={level >= 2 ? 394 : 228} />}
      {indices(count).map((i) => {
        const x = center(i, count),
          j = i + start
        return (
          <g key={j}>
            {!cache && <Link x={300} y={76} to={x} end={133} strong={a.weights[j] * 12} />}
            <Chip x={x} y={cache ? 67 : 149} w={count === 6 ? 88 : 103} color={j === n - 1 ? orange : blue}>
              {words[j]}
            </Chip>
            {cache ? (
              <>
                <Link x={x} y={90} end={146} />
                <Vector x={x} y={155} w={82} h={26} values={a.keys[j]} />
                <Vector x={x} y={214} w={82} h={26} values={a.values[j]} />
              </>
            ) : (
              <>
                <rect x={x - 39} y={182} width={78} height={12} rx={5} fill={gray} />
                <rect x={x - 39} y={182} width={78 * a.weights[j]} height={12} rx={5} fill="#8766df" />
                <Label x={x} y={217} mono>
                  {level === 0 ? '' : pct(a.weights[j])}
                </Label>
                {level >= 2 && <Vector x={x} y={237} w={76} h={15} values={a.values[j]} />}
                <Link x={x} y={level >= 2 ? 248 : 222} to={300} end={273} strong={a.weights[j] * 9} />
              </>
            )}
          </g>
        )
      })}
      {cache ? (
        <>
          <Label y={282}>{level === 0 ? 'Save these clues for later' : 'Keys above · values below'}</Label>
          <Label y={313} mono>
            {count} positions · example head
          </Label>
        </>
      ) : (
        <>
          <Vector y={284} values={a.mixed} w={level >= 2 ? 396 : 224} numeric={level >= 2} />
          <Label y={327}>
            {start
              ? 'Last 6 shown · earlier pieces ' + pct(a.weights.slice(0, start).reduce((a, b) => a + b, 0))
              : level === 0
                ? 'Blend the clues'
                : 'Weighted blend of values'}
          </Label>
        </>
      )}
    </>
  )
}

function Mix({ a, frame, s }: { a: ExampleLayer; frame: Frame; s: Settings }) {
  const level = useLevel()
  const n = a.branches.length
  const count = Math.min(n, 8)
  const routing = frame.stage === 'route'
  const waiting = ['fetch', 'transfer'].includes(frame.stage)
  const misses = frame.routes[0].misses
  if (waiting)
    return (
      <>
        <Label y={42}>Missing expert weights · {transfer(s, misses.length).volume}</Label>
        <Chip x={300} y={93} color={lilac} w={180}>
          {frame.stage === 'fetch' ? 'SSD' : 'System RAM'}
        </Chip>
        {misses.slice(0, 6).map((id, i) => {
          const x = center(i, Math.min(6, misses.length))
          return (
            <g key={id}>
              <Link x={300} y={117} to={x} end={195} />
              <Chip x={x} y={211} w={72} color={orange}>
                #{id + 1}
              </Chip>
            </g>
          )
        })}
        <Label y={283}>{frame.stage === 'fetch' ? 'Read into RAM' : 'Copy to GPU memory'}</Label>
      </>
    )
  return (
    <>
      <Label y={22}>
        {level === 0
          ? 'The pattern with its clues'
          : level === 1
            ? 'Input + attention'
            : 'Residual stream · x + attention(x)'}
      </Label>
      <Vector values={a.residual} y={53} numeric={level >= 2} w={level >= 2 ? 384 : 222} />
      {indices(count).map((i) => {
        const x = center(i, count),
          w = Math.min(130, 535 / count)
        return (
          <g key={i}>
            <Link x={300} y={71} to={x} end={117} />
            <Chip x={x} y={134} w={w - 5} color={orange}>
              {s.experts ? '#' + (a.selected[i] + 1) : 'Dense'}
            </Chip>
            {routing ? (
              <Label x={x} y={195} mono>
                {misses.includes(a.selected[i]) ? 'Load' : 'Ready'}
              </Label>
            ) : (
              <>
                <Vector x={x} y={184} w={w - 7} h={22} values={a.branches[i]} />
                <Link x={x} y={197} to={300} end={252} />
              </>
            )}
          </g>
        )
      })}
      {routing ? (
        <g>
          {indices(s.experts).map((i) => {
            const perRow = s.experts / 4
            const w = 512 / perRow
            return (
              <rect
                key={i}
                x={44 + (i % perRow) * w}
                y={220 + Math.floor(i / perRow) * 16}
                width={w - 3}
                height={13}
                rx={3}
                fill={a.selected.includes(i) ? '#fc8137' : gray}
              />
            )
          })}
          <Label y={315}>
            {n} of {s.experts} experts selected{models[s.model].hybrid && ' + 1 shared'}
          </Label>
        </g>
      ) : (
        <>
          <Vector y={263} values={a.output} numeric={level >= 2} w={level >= 2 ? 396 : 254} />
          <Label y={313}>
            {n > 8
              ? '8 of ' + n + ' shown · all contribute'
              : level === 0
                ? 'A refined pattern'
                : s.experts
                  ? 'Add the average expert update'
                  : 'Add the feed-forward update'}
          </Label>
        </>
      )}
    </>
  )
}
function Layers({
  layers,
  layer,
  s,
  jump,
}: {
  layers: ExampleLayer[]
  layer: number
  s: Settings
  jump: (n: number) => void
}) {
  const level = useLevel()
  const n = layers.length
  const current = layers[layer - 1]
  return (
    <>
      <Label y={23}>
        {layerDevice(s, layer)} · layer {layer} of {n}
      </Label>
      <Vector values={current.input} y={57} numeric={level > 1} w={384} />
      <Link x={300} y={76} end={107} />
      {layers.map((a, i) => {
        const w = 540 / n
        const x = 30 + i * w
        return (
          <g
            key={i}
            className="j-touch"
            role="button"
            tabIndex={0}
            aria-label={'Go to layer ' + (i + 1)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                jump(i + 1)
              }
            }}
            onClick={() => jump(i + 1)}
          >
            <rect x={x} y={106} width={w} height={105} fill="transparent" />
            {a.output.map((v, j) => (
              <rect
                key={j}
                x={x}
                y={108 + j * 17}
                width={w - 1}
                height={16}
                rx={2}
                fill={v < 0 ? '#957aea' : '#41c3af'}
                opacity={i >= layer ? 0.15 : 0.25 + Math.min(0.75, Math.abs(v))}
              />
            ))}
            {i === layer - 1 && (
              <rect
                x={x - 1}
                y={103}
                width={w + 1}
                height={110}
                fill="none"
                stroke="#f56521"
                strokeWidth={3}
                rx={3}
              />
            )}
          </g>
        )
      })}
      <Link x={30 + ((layer - 0.5) * 540) / n} y={214} to={300} end={253} />
      <Vector values={current.output} y={264} numeric={level > 1} w={384} />
      <Label y={316}>
        {level === 0 ? 'Each stripe is another round' : 'Each column is one layer’s output'}
      </Label>
    </>
  )
}

function Pick({
  s,
  frame,
  lesson,
  run,
  a,
}: {
  s: Settings
  frame: Frame
  lesson: number
  run: Run
  a: ExampleLayer
}) {
  const level = useLevel()
  const choices = distribution(s, lesson, frame.offset)
  const picked = frame.stage === 'sample'
  const word = run.words[frame.offset]
  const x = choices.findIndex((choice) => choice.word === word)
  return (
    <>
      <Label y={21}>{picked ? 'Choose one piece' : 'Final pattern → example scores'}</Label>
      <Vector values={a.output} y={51} w={level >= 2 ? 382 : 218} numeric={level >= 2} />
      {choices.map((c, i) => {
        const xx = center(i, 5)
        const height = c.probability * 90
        return (
          <g key={i}>
            <Link x={300} y={69} to={xx} end={112} />
            <Chip
              x={xx}
              y={128}
              w={105}
              color={!c.probability ? gray : picked && c.word === word ? orange : blue}
            >
              {c.word}
            </Chip>
            {level >= 2 && (
              <Label x={xx} y={173} mono>
                {sampleLogits[i].toFixed(1)}
              </Label>
            )}
            <rect
              className="j-probability"
              x={xx - 32}
              width={64}
              y={297 - height}
              height={height}
              rx={6}
              fill={picked && c.word === word ? orange : lilac}
              stroke={ink}
            />
            {level > 0 && (
              <Label x={xx} y={322} mono>
                {(c.probability * 100).toFixed(level >= 2 ? 1 : 0)}%
              </Label>
            )}
          </g>
        )
      })}
      <path d="M26 298H574" stroke={ink} strokeWidth={1.5} />
      {picked && (
        <text x={center(x, 5)} y={287 - choices[x].probability * 90} fill="#d9531a">
          ✓
        </text>
      )}
    </>
  )
}
function ReturnText({ frame, run }: { frame: Frame; run: Run }) {
  const level = useLevel()
  const reason = frame.stage === 'reason'
  const latest = reason ? 'R' + frame.token : run.words[frame.offset - 1]
  const final = frame === run.frames.at(-1)
  const answer = decode(run.words.slice(0, frame.offset)).trim()
  const generated = run.words.slice(0, frame.offset)
  const batch = generated.slice(
    run.frames.find((f) => f.pass === frame.pass && f.stage === 'sample')?.offset ?? 0,
  )
  const tokens = reason ? [latest] : batch
  return (
    <>
      <Label y={24}>{reason ? 'Extra step' : final ? 'Last output' : 'New output'}</Label>
      {tokens.map((v, i) => {
        const x = center(i, tokens.length)
        return (
          <g key={i}>
            {level > 0 && !reason && (
              <Label x={x} y={56} mono>
                #{tokenId(v)}
              </Label>
            )}
            <Chip x={x} y={89} color={orange} w={104}>
              {v}
            </Chip>
            <Link x={x} y={112} to={300} end={166} />
          </g>
        )
      })}
      <rect
        x={15}
        y={164}
        width={570}
        height={59}
        fill={reason ? lilac : mint}
        stroke={ink}
        strokeWidth={1.6}
        rx={10}
      />
      <text x={300} y={201} className="j-answer" style={{ fontSize: Math.min(25, 920 / answer.length) }}>
        {reason ? 'One more pass through the model' : answer}
      </text>
      {!final && (
        <>
          <Link x={300} y={224} end={261} />
          <Vector w={250} y={272} values={embedding(latest)} />
        </>
      )}
      <Label y={final ? 277 : 324}>
        {final ? 'Reached the output limit' : 'Next input · “' + latest + '”'}
      </Label>
    </>
  )
}

function Draft({ frame }: { frame: Frame }) {
  const draft = frame.drafts!
  return (
    <>
      <Label y={32}>Proposed pieces</Label>
      {draft.map((word, i) => {
        const x = center(i, draft.length)
        const drop = frame.accepted !== undefined && i > frame.accepted
        const target = frame.targets?.[i]
        return (
          <g key={i}>
            <Chip x={x} y={83} w={103} color={drop ? gray : lilac}>
              {word}
            </Chip>
            <Link x={x} y={106} end={194} />
            <Chip x={x} y={211} w={103} color={drop ? gray : target === word ? mint : target ? orange : blue}>
              {drop ? 'Skip' : (target ?? '?')}
            </Chip>
            <Label x={x} y={267}>
              {drop ? 'Drop' : target === word ? 'Keep' : target ? 'Correct' : 'Verify'}
            </Label>
          </g>
        )
      })}
      <Label y={312}>{frame.targets ? 'Target predictions' : 'Check together in one pass'}</Label>
    </>
  )
}

type Props = {
  s: Settings
  run: Run
  lesson: number
  frame?: Frame
  seek: (step: number) => void
  jump: (layer: number) => void
  choosePrompt: () => void
  changeClue: (n: number) => void
  pause: () => void
}
export function Journey({ s, run, lesson, frame, seek, jump, choosePrompt, changeClue, pause }: Props) {
  const level = useLevel()
  const [math, setMath] = useState(false)
  const [blocked, setBlocked] = useState(false)
  useEffect(() => setBlocked(false), [lesson])
  const passes = useMemo(() => journeyData(s, run, blocked), [s, run, blocked])
  const f = frame ?? run.frames[0]
  const { stage, pass, layer } = f
  const stop = stopFor[stage]
  const { words, layers } = passes[pass]
  const a = layers[layer - 1]
  const [selection, setSelection] = useState<number>()
  useEffect(() => setSelection(undefined), [run, pass])
  const pieces = pass ? [f.input] : run.prompt
  const focus = Math.min(selection ?? pieces.length - 1, pieces.length - 1)
  const simple = level === 0
  const complete = f === run.frames.at(-1)
  const picked = stage === 'sample'
  const projection = stage === 'project'
  const attention = stage === 'read'
  const bankPrompt = pass === 0 && f.input === 'bank'
  const bank = attention && bankPrompt
  const word = pieces[focus]
  const extra = thinking(s)
  const explanation: string[] = [
    simple ? 'Cut the sentence into pieces' : 'Text becomes tokens',
    simple ? 'Look up a pattern' : 'IDs become vectors',
    projection
      ? simple
        ? 'One pattern, three jobs'
        : 'Make a query, key and value'
      : attention
        ? simple
          ? 'Look back for clues'
          : 'Attention blends the context'
        : simple
          ? 'Remember the clues'
          : 'Save keys and values',
    stage === 'fetch' || stage === 'transfer'
      ? f.action
      : stage === 'compute' && s.experts
        ? simple
          ? 'Combine the helpers'
          : 'Combine expert outputs'
        : s.experts
          ? simple
            ? 'Pick the helpers'
            : 'Route to ' + s.active + ' experts'
          : 'Refine the pattern',
    f.handoff ? f.action : simple ? 'Repeat and refine' : 'Carry the vector through layers',
    f.drafts
      ? f.action
      : picked
        ? 'Choose “' + run.words[f.offset] + '”'
        : simple
          ? 'What could come next?'
          : 'Scores become probabilities',
    stage === 'reason'
      ? 'Extra pass ' + f.token + ' of ' + extra
      : complete
        ? 'Read the answer'
        : 'Turn IDs back into text',
  ]
  const notes = [
    simple
      ? 'A piece can be a whole word or just part of one. Tap a piece.'
      : 'Each piece gets a vocabulary ID. Tap one to trace its lookup.' +
        (level >= 2 ? ' · marks a leading space.' : ''),
    simple
      ? 'Each piece gets a pattern. Color and size show how its numbers differ.'
      : 'The ID selects a row of numbers. Purple is negative, teal is positive. Darker cells have larger magnitudes.',
    projection && bankPrompt
      ? 'The query from “bank” looks for a clue. Each key tells it where to look. Each value carries what it can learn there.'
      : projection
        ? simple
          ? 'Look at the last piece. It needs a way to find clues, be found and share information.'
          : 'The last piece drives the prediction. Three learned maps turn its pattern into a query to search, a key to match and a value to share.'
        : attention
          ? simple
            ? 'Follow the thickest paths. They bring the strongest clues into the new pattern.'
            : 'The query scores each key. Thicker paths give that position’s value more weight.'
          : simple
            ? 'Save the clues now so the next piece can use them too.'
            : models[s.model].hybrid
              ? 'Every fourth layer saves token history. The other layers update a running summary.'
              : 'Each layer keeps its own set so later tokens can look back.' +
                (s.mla ? ' MLA stores compressed versions.' : ''),
    bankPrompt && f.part !== 'bus'
      ? (a.residual[0] > 0
          ? 'The water clue'
          : a.residual[1] > 0
            ? 'The money clue'
            : 'The word without either clue') +
        ' is now part of the input. ' +
        (s.experts
          ? 'Selected experts refine this updated pattern.'
          : 'The feed-forward network refines this pattern.')
      : simple && s.experts > 0 && f.part !== 'bus'
        ? 'The helpers each make a small change. Put those changes together to improve the pattern.'
        : f.part === 'bus'
          ? 'Move the missing expert weights before using them.'
          : s.experts
            ? stage === 'route'
              ? 'The router selects a few experts for this piece. Orange shows which experts will run.'
              : 'Each expert proposes an update. Average their updates in this example, then add the result to the incoming pattern.'
            : 'One network transforms the pattern. Its update is added back to the input.',
    f.handoff
      ? 'Send the current vector to the next device.'
      : 'Each layer reads the previous result. Tap a column to inspect its input and output.',
    f.drafts
      ? 'Keep matches until the first error, correct it and skip later guesses.'
      : picked
        ? 'A taller bar means a greater chance of selection. Only one token is drawn.'
        : simple
          ? 'Taller bars mean better chances. These are pretend guesses.'
          : 'The output head usually scores each vocabulary entry. These five scores are scripted, so the attention experiment only changes the hidden states.',
    stage === 'reason'
      ? 'This placeholder takes another turn without adding visible text.'
      : complete
        ? 'Join the new pieces, keeping spaces and punctuation.'
        : 'Join the pieces. The latest one goes back through the model to predict what follows.',
  ]
  const shape = [
    'Qwen3 tokenizer · ' + run.prompt.length + ' integer IDs',
    'Embedding table · ' + models[s.model].vocab + ' × ' + s.width + ' → ' + s.width + ' channels',
    projection
      ? 'Preset · ' + s.width + ' input channels · example uses 6'
      : s.mla
        ? 'MLA · 576 cached values per position'
        : 'KV per position · 2 × ' + s.groups + ' × ' + models[s.model].headDim + ' · ' + s.kvBits + ' bit',
    s.width + ' → ' + (s.experts ? s.active + ' expert branches' : 'dense FFN') + ' → ' + s.width,
    'Layer ' + layer + ' / ' + s.layers + ' · ' + layerDevice(s, layer) + ' · width ' + s.width,
    f.drafts
      ? 'MTP · ' + f.drafts.length + ' proposals'
      : 'T = ' + s.temperature + ' · top-k = ' + s.topK + ' · top-p = ' + s.topP,
    stage === 'reason'
      ? 'Budget · ' + extra + ' extra positions'
      : f.offset + ' / ' + s.limit + ' tokens · pass ' + (pass + 1),
  ]
  const formulas = [
    'Token boundaries · ' + run.prompt.map((w) => piece(w).replace(' ', '·')).join(' | '),
    'x = E[' + (tokenId(word) ?? word) + '] · row norm ' + fmt(Math.hypot(...embedding(word))),
    projection
      ? 'Q, K, V = RMSNorm(x) × [Wq | Wk | Wv]'
      : 'α = softmax(qKᵀ / √6) · αV[0] = ' + fmt(a.mixed[0]),
    'y[0] = ' + fmt(a.residual[0]) + ' + (' + fmt(a.update[0]) + ') = ' + fmt(a.output[0]),
    '‖x‖₂ = ' + fmt(Math.hypot(...a.input)) + ' → ‖y‖₂ = ' + fmt(Math.hypot(...a.output)),
    f.drafts
      ? 'Verified prefix · ' + (f.accepted ?? 'pending')
      : 'p ∝ exp(logit / T) on retained set · draw = ' + sampleDraw(f.offset),
    'Cache budget · ' +
      Math.min(f.written, s.window || s.context) +
      ' / ' +
      (s.window || s.context) +
      ' positions',
  ]
  const steps = run.frames
  const index = steps.indexOf(f)
  function navigate(direction: number) {
    let k = index + direction
    while (steps[k]?.stage === 'sweep' && stage === 'sweep') k += direction
    if (steps[k]) seek(k + 1)
  }
  function goto(i: number) {
    const k = steps.findIndex(
      (t) => (i === 0 || t.pass === pass) && stopFor[t.stage] === i && (i !== 2 || t.stage === 'read'),
    )
    if (k >= 0) seek(k + 1)
  }
  let scene: ReactNode
  switch (stop) {
    case 0:
    case 1:
      scene = (
        <Split
          words={pieces}
          focus={focus}
          pick={(v) => {
            pause()
            setSelection(v)
          }}
          lookup={stop === 1}
        />
      )
      break
    case 2:
      scene = projection ? (
        <Project a={a} word={f.input} />
      ) : (
        <Attention a={a} words={words} cache={!attention} />
      )
      break
    case 3:
      scene = <Mix a={a} frame={f} s={s} />
      break
    case 4:
      scene = <Layers layers={layers} layer={layer} s={s} jump={jump} />
      break
    case 5:
      scene = f.drafts ? <Draft frame={f} /> : <Pick a={a} s={s} frame={f} lesson={lesson} run={run} />
      break
    case 6:
      scene = <ReturnText frame={f} run={run} />
  }
  return (
    <div className="journey-wrap">
      {math && (
        <Calculation
          a={a}
          words={words}
          layer={layer}
          s={s}
          step={stop}
          lesson={lesson}
          offset={Math.min(f.offset, s.limit - 1)}
          close={() => setMath(false)}
        />
      )}
      <div className="journey">
        <div className="journey-stops">
          {stops.map((name, i) => (
            <button
              key={name}
              aria-current={i === stop ? 'step' : undefined}
              className={i < stop ? 'visited' : ''}
              onClick={() => goto(i)}
              disabled={i === 5 && f.pass < extra}
            >
              <b>{i + 1}</b>
              {name}
            </button>
          ))}
        </div>
        <div className="journey-scene">
          <div className="j-heading">
            <h2>{bank ? 'What does “bank” mean here?' : explanation[stop]}</h2>
            {level === 3 && stop >= 2 && stop <= 5 && (
              <button
                className="inspect-math"
                onClick={() => {
                  pause()
                  setMath(true)
                }}
              >
                See math
              </button>
            )}
            <button aria-label="Change prompt" onClick={choosePrompt}>
              <Pencil />
              Prompt
            </button>
          </div>
          {bank ? (
            <BankAttention
              words={words}
              a={a}
              change={(i) => {
                setBlocked(false)
                changeClue(i)
              }}
              toggle={() => {
                pause()
                setBlocked(!blocked)
              }}
            />
          ) : (
            <>
              <svg viewBox="0 0 600 340" className="j-art" role="group" aria-label={explanation[stop]}>
                <g key={stage}>{scene}</g>
              </svg>
              <div className="j-note">{notes[stop]}</div>
              {level >= 2 && (
                <div className="j-formula">
                  {shape[stop]}
                  {level === 3 && <div>{formulas[stop]}</div>}
                </div>
              )}
            </>
          )}
        </div>
        <div className="j-footer">
          <button disabled={index === 0} onClick={() => navigate(-1)} aria-label="Previous transformation">
            <ArrowLeft />
          </button>
          <span>
            {bank ? 'Toy model' : pass === 0 ? 'Prompt' : 'Pass ' + (pass + 1)} ·{' '}
            {bank
              ? 'Hand-set features'
              : stop === 0
                ? 'Qwen3 token IDs'
                : simple
                  ? 'Example'
                  : '6-value example'}
            {s.prefix && stop === 2 ? ' · prior prefix omitted' : ''}
          </span>
          <button className="primary" onClick={() => (complete ? seek(1) : navigate(1))}>
            {complete ? 'Restart' : 'Next'}
            <ArrowRight />
          </button>
        </div>
      </div>
    </div>
  )
}
