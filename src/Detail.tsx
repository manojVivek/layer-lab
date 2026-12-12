import { createContext, useContext, useState, type ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'
import './detail.css'

const levels = ['ELI5', 'Visual', 'Engineer', 'Research scientist']
const Detail = createContext({ level: 1, change: (_level: number) => {} })
export const useLevel = () => useContext(Detail).level

export function DetailProvider({ children }: { children: ReactNode }) {
  const [level, setLevel] = useState(() => {
    try {
      const saved = levels.indexOf(localStorage.getItem('layerlab.detail') ?? '')
      if (saved >= 0) return saved
    } catch {}
    return 1
  })
  function change(next: number) {
    setLevel(next)
    try {
      localStorage.setItem('layerlab.detail', levels[next])
    } catch {}
  }
  return <Detail.Provider value={{ level, change }}>{children}</Detail.Provider>
}
export function DetailSelect() {
  const { level, change } = useContext(Detail)
  return (
    <label className="detail-select" title="Visual detail level">
      <span className="depth-bars">
        {levels.map((name, i) => (
          <i key={name} style={{ height: 6 + 3 * i, background: i <= level ? '#e45919' : '#e1e2e6' }} />
        ))}
      </span>
      <span className="depth-label">Detail</span>
      {['ELI5', 'Visual', 'Engineer', 'Scientist'][level]}
      <ChevronDown />
      <select aria-label="Visual detail level" value={level} onChange={(e) => change(+e.target.value)}>
        {levels.map((name, i) => (
          <option value={i} key={name}>
            {name}
          </option>
        ))}
      </select>
    </label>
  )
}
