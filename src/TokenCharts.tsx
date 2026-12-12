import { distribution, indices, type Frame, type Settings } from './simulation'

export function Probabilities({ s, lesson, offset = 0 }: { s: Settings; lesson: number; offset?: number }) {
  const forecast = distribution(s, lesson, offset)
  return (
    <div className="distribution">
      {forecast.map((p) => (
        <div key={p.word}>
          <span>{p.word}</span>
          <div>
            <i style={{ width: p.probability * 100 + '%' }} />
          </div>
          <b>{(p.probability * 100).toFixed(1)}%</b>
        </div>
      ))}
    </div>
  )
}

export function Drafts({ frame, slots }: { frame?: Frame; slots: number }) {
  const proposals = frame?.drafts ?? indices(slots).map((i) => 't+' + (i + 1))
  const accepted = frame?.accepted
  return (
    <div className="drafts">
      {proposals.map((word, i) => {
        const mismatch = i === accepted
        let state = ''
        if (accepted !== undefined) state = i < accepted ? 'yes' : mismatch ? 'no' : 'discard'
        return (
          <span key={i}>
            <b className={state}>{word}</b>
            {mismatch && <b className="yes">→ {frame?.replacement}</b>}
          </span>
        )
      })}
    </div>
  )
}
