import { gatesFor, summarize } from '../labels'
import type { QueryResponse } from '../types'
import { ExhibitChips, type ExhibitMap } from './ExhibitChips'
import { GateRail } from './GateRail'
import { Score } from './Meter'
import { StatusIcon, type StatusKind } from './StatusIcon'

type Props = {
  result: QueryResponse
  info: ExhibitMap
  selected: string | null
  onSelect: (id: string | null) => void
}

const ICON: Record<string, StatusKind> = { answered: 'ok', partial: 'partial', withheld: 'stop' }

export function Verdict({ result, info, selected, onSelect }: Props) {
  const s = summarize(result)
  const split = result.parts.length > 0
  return (
    <section className={`verdict verdict--${s.kind}`} aria-labelledby="verdict-title">
      <p className="verdict__asked">{result.question}</p>
      <div className="verdict__head">
        <StatusIcon kind={ICON[s.kind]} size={44} />
        <h2 id="verdict-title" className="verdict__word">
          {s.word}
        </h2>
        {!split && result.grounding_score !== null && <Score label="Grounding" value={result.grounding_score} />}
      </div>
      <p className="verdict__detail">{s.detail}</p>
      {!split && result.answer && <p className="verdict__answer">{result.answer}</p>}
      {!split && !result.abstained && (
        <ExhibitChips label="Evidence" ids={result.evidence_chunk_ids} info={info} selected={selected} onSelect={onSelect} />
      )}
      {!split && <GateRail gates={gatesFor(result.abstained, result.abstain_reason, result.grounding_score)} />}
    </section>
  )
}
