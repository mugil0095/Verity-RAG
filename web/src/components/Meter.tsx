import { score } from '../labels'

// A 0..1 reading drawn as a thin bar. The number always sits beside it, so the bar is never the
// only carrier of the value.
export function Meter({ label, value }: { label: string; value: number }) {
  const ratio = Math.min(Math.max(value, 0), 1)
  return (
    <span
      className="meter"
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={1}
      aria-valuenow={value}
      aria-valuetext={score(value)}
    >
      <span className="meter__fill" style={{ width: `${ratio * 100}%` }} />
    </span>
  )
}

export function Score({ label, value }: { label: string; value: number }) {
  return (
    <span className="score">
      <span className="score__label">{label}</span>
      <Meter label={label} value={value} />
      <span className="score__value">{score(value)}</span>
    </span>
  )
}
