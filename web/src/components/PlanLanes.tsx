import { abstainCopy, gatesFor } from '../labels'
import type { Part, QueryResponse } from '../types'
import { ExhibitChips, type ExhibitMap } from './ExhibitChips'
import { GateRail } from './GateRail'
import { Score } from './Meter'
import { StatusIcon } from './StatusIcon'
import { StepList } from './StepList'

type Shared = { info: ExhibitMap; selected: string | null; onSelect: (id: string | null) => void }

function Lane({ index, part, ...shared }: Shared & { index: number; part: Part }) {
  const why = abstainCopy(part.abstain_reason)
  return (
    <article className={part.abstained ? 'lane lane--withheld' : 'lane'} aria-labelledby={`lane-${index}`}>
      <h3 id={`lane-${index}`} className="lane__title">
        Part {index + 1}
      </h3>
      <p className="lane__question">{part.sub_question}</p>
      <p className="lane__outcome">
        <StatusIcon kind={part.abstained ? 'stop' : 'ok'} />
        <strong>{part.abstained ? 'Withheld' : 'Answered'}</strong>
        {part.abstained && <span>{why.title}</span>}
      </p>
      {part.abstained && <p className="lane__why">{why.why}</p>}
      {part.answer && <p className="lane__answer">{part.answer}</p>}
      <GateRail gates={gatesFor(part.abstained, part.abstain_reason, part.grounding_score)} />
      {part.grounding_score !== null && <Score label="Grounding" value={part.grounding_score} />}

      <h4 className="lane__heading">Retriever</h4>
      <StepList steps={part.retriever_steps} question={part.sub_question} />
      <h4 className="lane__heading">Verifier</h4>
      <StepList steps={part.verifier_steps} question={part.sub_question} />
      <h4 className="lane__heading">{part.abstained ? 'Passages considered' : 'Evidence'}</h4>
      <ExhibitChips ids={part.evidence_chunk_ids} {...shared} />
    </article>
  )
}

export function PlanLanes({ result, ...shared }: Shared & { result: QueryResponse }) {
  const last = result.trace.length - 1
  const coordinator = result.trace.filter((s, i) => s.action === 'plan' || s.action === 'merge' || i === last)
  return (
    <section className="plan" aria-labelledby="plan-title">
      <h2 id="plan-title" className="section-title">
        The question was split into {result.parts.length} parts
      </h2>
      <p className="section-note">Each part got its own retriever and verifier. A coordinator merged what they found.</p>
      <div className="lanes">
        {result.parts.map((part, i) => (
          <Lane key={i} index={i} part={part} {...shared} />
        ))}
      </div>
      <details className="coordinator">
        <summary>Coordinator</summary>
        <StepList steps={coordinator} />
        {result.answer && (
          <>
            <h3 className="coordinator__heading">Merged answer</h3>
            <p className="coordinator__answer">{result.answer}</p>
          </>
        )}
      </details>
    </section>
  )
}
