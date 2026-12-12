import { Eye, EyeOff } from 'lucide-react'
import { useLevel } from './Detail'
import { bankExamples, bankLesson } from './simulation'
import type { ExampleLayer } from './journey'
import './bank.css'

// Two possible associations. Their strength comes from the two channels in the head output.
function River() {
  return (
    <g stroke="#24475a" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round">
      <rect width="182" height="102" fill="#d6efff" rx="11" />
      <circle cx="141" cy="24" r="15" fill="#ffd578" stroke="none" />
      <path d="M14 22h40c-1-6-7-8-12-7-4-12-18-9-20 2-5-1-7 2-8 5" fill="white" stroke="none" />
      <path d="M1 61Q20 46 38 51Q68 17 119 54Q154 34 181 52V88H1Z" fill="#88c795" />
      <path d="M1 69Q54 56 96 61Q135 61 181 65V91Q181 101 171 101H11Q1 101 1 91Z" fill="#71c8f5" />
      <path d="M1 57Q42 52 106 64Q115 67 79 71Q44 75 30 101H11Q1 101 1 91Z" fill="#ffca80" />
      <path d="M1 56Q34 49 106 64Q48 59 1 84" fill="#ade183" />
      <path d="M31 61v-25" strokeWidth="5" stroke="#7b563e" />
      <path d="M16 43l8-14h-4l11-17 12 17h-4l8 14Z" fill="#2d916c" />
      <path d="M76 83h21m6 0h7m20-6h29M54 94h17m48-3h14m-19-22h19" stroke="white" strokeWidth="3" />
      <path d="M12 69l-3-6m7 5 2-7m47 4-3-5" />
    </g>
  )
}
function Bank() {
  return (
    <g stroke="#413960" strokeWidth="1.6" strokeLinejoin="round">
      <rect width="182" height="102" fill="#ede8ff" rx="11" />
      <path d="M6 92V43H28V27H43V92M138 92V40H160V55H176V92" fill="#d6cbf5" stroke="none" />
      <path d="M9 92h165" />
      <rect x="43" y="35" width="96" height="49" fill="#8579be" />
      <rect x="81" y="55" width="20" height="29" fill="#584884" />
      {[44, 66, 103, 125].map((x) => (
        <g key={x}>
          <rect x={x} y="36" width="13" height="46" fill="white" />
          <path d={`M${x + 9} 42v36`} stroke="#c3b5eb" strokeWidth="4" />
          <rect x={x - 2} y="37" width="17" height="5" fill="#b4a6e6" />
        </g>
      ))}
      <path d="M37 34 91 8l54 26v5H37Z" fill="#aea0f3" />
      <path d="M48 32h86L91 12Z" fill="#f8f5ff" />
      <circle cx="91" cy="24" r="6" fill="#ffd361" />
      <path d="M35 91V85H40V80H142V85H147V91Z" fill="#c0b4fb" />
      <path d="M40 85h102" />
      {[0, 1, 2].map((i) => (
        <rect key={i} x="133" y={86 - 6 * i} width="26" height="6" rx="3" fill="#ffbd52" />
      ))}
      <circle cx="160" cy="78" r="14" fill="#ffde78" />
      <circle cx="160" cy="78" r="9" stroke="#c8872a" fill="none" />
    </g>
  )
}

export function BankAttention({
  words,
  a,
  change,
  toggle,
}: {
  words: string[]
  a: ExampleLayer
  change: (lesson: number) => void
  toggle: () => void
}) {
  const level = useLevel()
  const clue = words[3]
  const blocked = a.blockedIndex === 3
  const [water, cash] = a.mixed
  const neutral = water === cash
  const accent = neutral ? '#9295a3' : water > cash ? '#087d78' : '#7156bf'
  const positions = [50, 159, 264, 377, 523]
  const result = blocked
    ? '“' + clue + '” is still in the sentence. Blocking its connection leaves “bank” without a clue.'
    : neutral
      ? '“Old” adds no water or money clue. Both meanings are still possible.'
      : water > cash
        ? '“River” gives “bank” a water clue. A bank can be the land beside a river.'
        : '“Savings” gives “bank” a money clue. A place to deposit money fits here.'
  return (
    <div className="bank-demo">
      <div className="bank-controls">
        <span>Swap the clue</span>
        <div role="group" aria-label="Context word" className="segments">
          {bankExamples.map((e, i) => (
            <button key={e.clue} aria-pressed={e.clue === clue} onClick={() => change(bankLesson + i)}>
              {e.clue}
            </button>
          ))}
        </div>
        <button className="block-clue" aria-pressed={blocked} onClick={toggle}>
          {blocked ? <Eye /> : <EyeOff />}
          {blocked ? 'Restore clue' : 'Block clue'}
        </button>
      </div>
      <svg className="bank-art" viewBox="0 0 600 330" role="img" aria-label={words.join(' ') + '. ' + result}>
        {words.slice(0, 4).map((w, i) => {
          const d = `M${positions[i]} 76 C${positions[i]} ${-12 + i * 16} 523 ${-12 + i * 16} 523 76`
          if (i === 3 && blocked)
            return <path key={w} d={d} stroke="#c8c9d4" strokeWidth="2" strokeDasharray="5 5" fill="none" />
          const active = i === 3 && !neutral
          return (
            <g key={w}>
              <path
                d={d}
                stroke={active ? accent : '#c8c9d4'}
                strokeWidth={1.3 + a.weights[i] * 6}
                fill="none"
              />
              {active && <path className="clue-flow" d={d} stroke="white" strokeWidth="2.8" fill="none" />}
            </g>
          )
        })}
        <path d="M515 65h16l-8 12z" fill={accent} />
        {words.map((w, i) => {
          const width = [74, 110, 76, 126, 105][i]
          const x = positions[i]
          return (
            <g key={i}>
              <rect
                x={x - width / 2}
                y="77"
                width={width}
                height="42"
                rx="9"
                fill={i === 4 ? '#ffe2ce' : i === 3 ? accent : '#f2f3f8'}
                stroke={i === 4 ? '#df692d' : i === 3 ? accent : '#dadce6'}
                strokeWidth="1.8"
              />
              <text
                textDecoration={i === 3 && blocked ? 'line-through' : undefined}
                x={x}
                y={105}
                fill={i === 3 ? 'white' : '#292a39'}
              >
                {w}
              </text>
              {level > 0 && (
                <text x={x} y={141} className="bank-weight" fill={i === 3 ? accent : '#686b7d'}>
                  {(100 * a.weights[i]).toFixed(1)}%
                </text>
              )}
            </g>
          )
        })}
        {[water, cash].map((v, i) => {
          const active = v > 0
          const x = i ? 426 : 174
          return (
            <g key={i}>
              <path
                d={`M523 148C523 170 ${x} 149 ${x} 181`}
                fill="none"
                stroke={active ? accent : '#c8c9d4'}
                strokeWidth={active ? 4 : 2}
                strokeDasharray={active ? '' : '5 5'}
              />
              <g
                transform={`translate(${x - 91} 181)`}
                className={active ? 'chosen-meaning' : neutral ? '' : 'faint-meaning'}
              >
                {active && (
                  <rect
                    x="-5"
                    y="-5"
                    width="192"
                    height="112"
                    rx="14"
                    fill="white"
                    stroke={accent}
                    strokeWidth="3"
                  />
                )}
                {i ? <Bank /> : <River />}
              </g>
              <text x={x} y="315" fill={active ? accent : '#656879'}>
                {i ? 'A place for money' : 'The water’s edge'}
              </text>
            </g>
          )
        })}
      </svg>
      <div className="bank-summary" aria-live="polite">
        <strong>{result}</strong>
        <span>
          {level === 0
            ? 'Same word, different clues. Try swapping the word before “bank.”'
            : 'Attention mixes information into “bank.” The percentages are the weights it gives each piece.'}
        </span>
        {level >= 2 && (
          <code>
            Clue weight {a.weights[3].toFixed(3)} × value [
            {a.values[3]
              .slice(0, 2)
              .map((v) => v.toFixed(0))
              .join(', ')}
            ] → water {water.toFixed(3)} · money {cash.toFixed(3)}
          </code>
        )}
        {level === 3 && (
          <code>h′ = h + Σ αᵢvᵢ = [{a.residual.map((v) => Number(v.toFixed(3))).join(', ')}]</code>
        )}
      </div>
    </div>
  )
}
