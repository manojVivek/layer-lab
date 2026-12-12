import { type ReactNode } from 'react'
import { indices, models, routeForToken, type Settings } from './simulation'
import { pageTable, prefixReuse, schedule, sentence, type speculation } from './experiments'

const ink = '#393847',
  purple = '#bcb1fc',
  mint = '#94e3cd',
  blue = '#a8ceff',
  orange = '#ff904d',
  cream = '#ffdaae',
  idle = '#e9ebf1'
const series = [purple, mint, cream, blue, '#ffad9d', '#f5d96d']

function Box({
  x,
  y,
  w,
  h = 26,
  fill = idle,
  children,
  soft = false,
}: {
  x: number
  y: number
  w: number
  h?: number
  fill?: string
  children?: ReactNode
  soft?: boolean
}) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <rect
        width={w}
        height={h}
        y={soft ? 0 : 3}
        fill={soft ? fill : ink}
        rx={Math.min(5, w / 5)}
        opacity={soft ? 1 : 0.78}
      />
      <rect
        width={w}
        height={h}
        rx={Math.min(5, w / 5)}
        fill={fill}
        stroke={soft ? '#d6d8e2' : ink}
        strokeWidth={soft ? 1 : 1.15}
      />
      {children !== undefined && (
        <text className="figure-value" x={w / 2} y={h / 2 + 5}>
          {children}
        </text>
      )}
    </g>
  )
}
function Title({ y, children }: { y: number; children: ReactNode }) {
  return (
    <text className="figure-title" x="220" y={y}>
      {children}
    </text>
  )
}
function Wire({
  from,
  to,
  top,
  bottom,
  active = false,
}: {
  from: number
  to: number
  top: number
  bottom: number
  active?: boolean
}) {
  const mid = (top + bottom) / 2
  const path = `M${from} ${top} C${from} ${mid} ${to} ${mid} ${to} ${bottom}`
  return (
    <g>
      <path d={path} fill="none" stroke={active ? '#db5a19' : '#9d97bd'} strokeWidth={active ? 2 : 1.2} />
      {active && <path className="wire-pulse" d={path} fill="none" />}
    </g>
  )
}

export function Attention({ s, focus }: { s: Settings; focus: number }) {
  const heads = models[s.model].heads
  const groups = s.mla ? 1 : s.groups
  const center = (i: number, n: number) => 20 + ((i + 0.5) * 400) / n
  const width = Math.min(67, 400 / groups - 3)
  const selected = Math.floor((focus * groups) / heads)
  return (
    <>
      <Title y={24}>{heads} query heads</Title>
      {indices(heads).map((i) => {
        const x = center(i, heads)
        const group = Math.floor((i * groups) / heads)
        const active = group === selected
        return (
          <g key={i}>
            <Wire from={x} to={center(group, groups)} top={78} bottom={180} active={active} />
            <Box
              x={x - 200 / heads + 1.6}
              y={43}
              w={400 / heads - 3.2}
              h={36}
              fill={i === focus ? orange : active ? cream : purple}
            />
            {i === focus && <path d={`M${x - 5} 30h10l-5 8z`} fill="#d64c11" />}
          </g>
        )
      })}
      {s.mla ? (
        <g>
          <Box x={56} w={328} y={179} h={34} fill={mint}>
            512 latent values
          </Box>
          <Box x={119} w={202} y={222} fill={blue}>
            64 positional values
          </Box>
        </g>
      ) : (
        indices(groups).map((i) => (
          <g key={i}>
            <Box
              x={center(i, groups) - width / 2}
              w={width}
              y={180}
              h={26}
              fill={i === selected ? '#50c8a3' : mint}
            >
              {width >= 29 ? 'K' : ''}
            </Box>
            <Box
              x={center(i, groups) - width / 2}
              w={width}
              y={216}
              h={26}
              fill={i === selected ? '#76aff7' : blue}
            >
              {width >= 29 ? 'V' : ''}
            </Box>
          </g>
        ))
      )}
      <Title y={282}>
        {s.mla
          ? 'Shared compressed history'
          : groups + ' key / value ' + (groups === 1 ? 'pair' : 'pairs') + ' per token'}
      </Title>
    </>
  )
}

export function Experts({ s, step }: { s: Settings; step: number }) {
  const moe = s.experts > 0
  const selected = moe ? routeForToken(s, step - 1, 1) : []
  return (
    <>
      <Box x={165} w={110} y={12} fill={blue}>
        Token {step}
      </Box>
      <Wire from={220} to={220} top={40} bottom={66} active />
      {moe ? (
        <g>
          <Box x={166} w={108} y={66} fill={cream}>
            Router
          </Box>
          {indices(s.experts).map((i) => (
            <Box x={30 + (i % 16) * 24} y={125 + Math.floor(i / 16) * 16} h={10} w={19} key={i} soft />
          ))}
          {selected.map((i) => (
            <Wire
              key={i}
              from={220}
              to={40 + (i % 16) * 24}
              top={95}
              bottom={125 + Math.floor(i / 16) * 16}
              active
            />
          ))}
          {selected.map((i) => (
            <Box
              x={30 + (i % 16) * 24}
              y={125 + Math.floor(i / 16) * 16}
              h={10}
              w={19}
              key={i}
              fill={orange}
            />
          ))}
        </g>
      ) : (
        <g>
          {indices(12).map((i) => (
            <Wire from={220} to={55 + i * 30} top={68} bottom={123} key={i} active />
          ))}
          {indices(12).map((i) => (
            <Box key={i} x={43 + i * 30} y={122} w={24} h={120} fill={cream} />
          ))}
          {indices(5).map((row) => (
            <path key={row} d={`M43 ${142 + row * 20}h354`} stroke={ink} opacity=".4" />
          ))}
        </g>
      )}
      <Title y={282}>{moe ? s.active + ' of 128 experts active' : 'One shared feed-forward network'}</Title>
    </>
  )
}

export function WindowMask({ step, window }: { step: number; window: number }) {
  return (
    <>
      <Title y={21}>Keys visible to each query</Title>
      {indices(16).map((row) => (
        <g key={row}>
          {indices(16).map((col) => {
            const allowed = col <= row && row - col < window
            const active = row === step - 1
            return (
              <rect
                key={col}
                x={78 + col * 18}
                y={37 + row * 13.5}
                width="15.6"
                height="11.2"
                rx="2.4"
                fill={row >= step || col > row ? '#e7e8f0' : !allowed ? '#fff' : active ? orange : mint}
                stroke={allowed && row < step ? ink : '#d5d8e0'}
                strokeWidth=".7"
              />
            )
          })}
          {row === step - 1 && (
            <text x="48" y={48 + row * 13.5} className="figure-value">
              Q{step}
            </text>
          )}
        </g>
      ))}
      <Title y={281}>
        Token {step} reads positions {Math.max(1, step - window + 1)}–{step}
      </Title>
    </>
  )
}

export function History({ tokens, attention }: { tokens: number; attention: number }) {
  return (
    <>
      <Title y={21}>State retained by 8 layers</Title>
      {indices(8).map((i) => {
        const kv = attention > 0 && (i + 1) % (8 / attention) === 0
        return (
          <g key={i}>
            <text className="figure-value" x="58" y={52 + i * 27}>
              {kv ? 'KV' : 'State'}
            </text>
            <rect x="100" y={35 + i * 27} width={310} height="21" rx="4" fill="#ebedf3" />
            {kv ? (
              <Box x={100} y={35 + i * 27} w={(310 * tokens) / 32} h={18} fill={mint} />
            ) : (
              <g>
                <Box x={100} y={35 + i * 27} w={(310 * 4) / 32} h={18} fill={purple} />
                <path
                  d={`M150 ${44 + i * 27}a10 7 0 1 1 9 6l4 -4m-4 4 6 1`}
                  stroke="#8273d4"
                  strokeWidth="1.6"
                  fill="none"
                />
              </g>
            )}
          </g>
        )
      })}
      <Title y={281}>
        {attention} attention · {8 - attention} state-space layers
      </Title>
    </>
  )
}

export function Packing({ bytes, payload }: { bytes: number; payload: number }) {
  const side = 32
  return (
    <>
      <Title y={23}>256 weights · one tile per byte</Title>
      {indices(512).map((i) => (
        <rect
          key={i}
          x={28 + (i % side) * 12}
          y={48 + Math.floor(i / side) * 12}
          width="10"
          height="10"
          rx="2"
          stroke={i < bytes ? '#67627f' : 'none'}
          strokeWidth=".6"
          fill={i >= bytes ? idle : i < payload ? purple : orange}
        />
      ))}
      <Title y={276}>
        {payload} B weights + {bytes - payload} B metadata
      </Title>
    </>
  )
}

const original = ['Write', 'a', 'short', 'story', 'about', 'a', 'blue', 'bird']
const other = ['Tell', 'the', 'long', 'poem', 'on', 'one', 'red', 'fox']
export function Prefix({ shared, block, enabled }: { shared: number; block: number; enabled: boolean }) {
  const reuse = enabled ? prefixReuse(shared, block) : 0
  return (
    <>
      <Title y={24}>Previous prompt</Title>
      {indices(8).map((i) => {
        const x = 12 + i * 52
        const hit = i < reuse
        return (
          <g key={i}>
            <Wire from={x + 24} to={x + 24} top={79} bottom={196} active={hit} />
            <Box x={x} y={45} w={48} h={32} fill={blue}>
              {original[i]}
            </Box>
            <Box x={x} y={191} w={48} h={32} fill={hit ? mint : i === shared ? '#ffafa2' : cream}>
              {i === shared ? other[i] : original[i]}
            </Box>
          </g>
        )
      })}
      {indices(8 / block).map((i) => (
        <Box
          key={i}
          x={12 + i * 52 * block}
          y={119}
          w={52 * block - 4}
          h={30}
          fill={i * block < reuse ? mint : idle}
        >
          {i * block < reuse ? 'Hit' : 'Miss'}
        </Box>
      ))}
      <Title y={266}>New prompt · {reuse} positions reused</Title>
    </>
  )
}

export function Pages({ tokens, block, paged }: { tokens: number; block: number; paged: boolean }) {
  const { pages } = pageTable(tokens, block, paged)
  const pitch = 384 / pages.length
  return (
    <>
      <Title y={23}>Logical blocks · {block} tokens each</Title>
      {pages.map((id, i) => {
        const x = 28 + pitch * (i + 0.5)
        return (
          <g key={i}>
            <Wire
              from={x}
              to={52 + id * 48}
              top={83}
              bottom={177}
              active={i === Math.floor((tokens - 1) / block)}
            />
            <Box x={x - 20} y={48} w={40} h={34} fill={series[i % 6]}>
              B{i + 1}
            </Box>
          </g>
        )
      })}
      {indices(8).map((id) => {
        const i = pages.indexOf(id)
        return (
          <g key={id}>
            <rect
              x={31 + id * 48}
              y="177"
              width="42"
              height="62"
              rx="5"
              fill={i < 0 ? '#f5f6f9' : 'white'}
              stroke={i < 0 ? '#b3b7c2' : ink}
              strokeDasharray={i < 0 ? '4 3' : 'none'}
            />
            {i >= 0 &&
              indices(block).map((t) => (
                <rect
                  key={t}
                  x={35 + id * 48}
                  y={181 + (t * 54) / block}
                  width={34}
                  height={54 / block - 1}
                  rx={2}
                  fill={i * block + t < tokens ? series[i % 6] : idle}
                />
              ))}
            <text x={52 + id * 48} y={258} className="figure-value">
              {id + 1}
            </text>
          </g>
        )
      })}
      <Title y={286}>Physical slots in GPU memory</Title>
    </>
  )
}

export function Batches({
  slots,
  continuous,
  tick,
  max,
}: {
  slots: number
  continuous: boolean
  tick: number
  max: number
}) {
  const { jobs, ticks } = schedule(slots, continuous)
  const cell = 364 / max
  return (
    <>
      <Title y={28}>One column per decode step</Title>
      {indices(slots).map((lane) => (
        <g key={lane} transform={`translate(0 ${143 - (slots - 1) * 25 + lane * 50})`}>
          <text x={30} y={6} className="figure-value">
            S{lane + 1}
          </text>
          {indices(max).map((t) => {
            const job = jobs.find((j) => j.lane === lane && j.start <= t && j.end > t)
            return (
              <g key={t} opacity={t < tick ? 1 : 0.26}>
                <Box
                  x={54 + cell * t}
                  y={-18}
                  w={cell - 3}
                  h={36}
                  fill={job ? series[job.id.charCodeAt(0) - 65] : idle}
                  soft={!job}
                >
                  {job?.id}
                </Box>
              </g>
            )
          })}
        </g>
      ))}
      <path d={`M${54 + tick * cell} 42v201`} stroke="#ff6424" strokeWidth="2.5" />
      <Title y={278}>
        {jobs.filter((job) => job.end <= tick).length} of 6 complete · {ticks} steps total
      </Title>
    </>
  )
}

export function Speculation({
  round,
  serial,
}: {
  round: ReturnType<typeof speculation>[number]
  serial: boolean
}) {
  const n = round.draft.length
  const center = (i: number) => 220 + (i - (n - 1) / 2) * 94
  const confirmed = sentence.slice(0, round.end)
  const row = (words: string[], y: number) =>
    words.map((word, i) => (
      <Box key={i} x={7 + i * 53.5} w={51} h={32} y={y} fill={i < round.offset ? idle : mint}>
        {word}
      </Box>
    ))
  if (serial)
    return (
      <>
        <Title y={35}>Predict one token at a time</Title>
        {indices(round.end).map((i) => (
          <Wire
            key={i}
            from={32 + i * 53.5}
            to={32 + i * 53.5}
            top={109}
            bottom={180}
            active={i >= round.offset}
          />
        ))}
        {indices(round.end).map((i) => (
          <Box key={i} x={10 + i * 53.5} y={77} w={45} h={30} fill={purple}>
            {i + 1}
          </Box>
        ))}
        {row(confirmed, 180)}
        <Title y={266}>
          {round.end} target {round.end === 1 ? 'call' : 'calls'} for {round.end}{' '}
          {round.end === 1 ? 'token' : 'tokens'}
        </Title>
      </>
    )
  return (
    <>
      <Title y={23}>Draft model predictions</Title>
      {round.draft.map((word, i) => {
        const dropped = round.miss >= 0 && i > round.miss
        return (
          <g key={i}>
            <Wire from={center(i)} to={center(i)} top={76} bottom={126} active={!dropped} />
            <Box
              x={center(i) - 42}
              y={42}
              w={84}
              h={32}
              fill={dropped ? idle : i === round.miss ? '#ffafa2' : mint}
            >
              {word}
            </Box>
            <Box x={center(i) - 42} y={126} w={84} h={32} fill={dropped ? idle : purple}>
              {dropped ? 'Skip' : round.targets[i]}
            </Box>
          </g>
        )
      })}
      <text className="figure-value" x="220" y="105" stroke="#fafbfc" strokeWidth="8" paintOrder="stroke">
        Verify together
      </text>
      <Title y={201}>
        {round.miss >= 0
          ? 'Correct the first mismatch'
          : round.extra
            ? 'Full match + bonus token'
            : 'Full match'}
      </Title>
      {row(confirmed, 224)}
    </>
  )
}
