import { actionLabel, stepFacts } from '../labels'
import type { Step } from '../types'

type Props = { steps: Step[]; question?: string }

export function StepList({ steps, question }: Props) {
  if (steps.length === 0) return null
  return (
    <ol className="steps">
      {steps.map((s, i) => {
        const facts = stepFacts(s)
        // Show the query only when it is news: a rewritten one, or one that differs from the question.
        const showQuery = s.action === 'reformulate' || (s.action === 'retrieve' && !!question && s.query_used !== question)
        return (
          <li key={i} className="step">
            <p className="step__what" title={s.action}>
              {actionLabel(s.action)}
            </p>
            {facts && <p className="step__facts">{facts}</p>}
            {showQuery && <p className="step__query">{s.query_used}</p>}
          </li>
        )
      })}
    </ol>
  )
}
