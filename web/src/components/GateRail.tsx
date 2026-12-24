import { STAGE_LABEL, type Gate, type GateState } from '../labels'
import { StatusIcon, type StatusKind } from './StatusIcon'

const ICON: Record<GateState, StatusKind> = { passed: 'ok', partial: 'partial', stopped: 'stop' }
const WORDS: Record<GateState, string> = {
  passed: 'passed',
  partial: 'only some claims backed',
  stopped: 'stopped the answer',
}

// The checks the response can vouch for, in pipeline order: the ones that passed, then the one
// that stopped the answer, if any.
export function GateRail({ gates }: { gates: Gate[] }) {
  if (gates.length === 0) return null
  return (
    <ol className="gates" aria-label="Checks this answer went through">
      {gates.map((g) => (
        <li key={g.stage} className={`gate gate--${g.state}`}>
          <StatusIcon kind={ICON[g.state]} size={18} />
          <span className="gate__name">{STAGE_LABEL[g.stage]}</span>
          <span className="gate__state">{WORDS[g.state]}</span>
        </li>
      ))}
    </ol>
  )
}
