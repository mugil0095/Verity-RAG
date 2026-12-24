import { useEffect, useRef, useState } from 'react'
import { count, prettyTitle, score } from '../labels'
import type { Evidence } from '../types'
import type { ExhibitMap } from './ExhibitChips'

type Props = {
  evidence: Evidence[]
  info: ExhibitMap
  selected: string | null
  onSelect: (id: string | null) => void
  withheld: boolean
}

// About four lines of the evidence column; longer passages start collapsed.
const LONG = 240

function Passage({ item, label, on, onToggle }: { item: Evidence; label: string; on: boolean; onToggle: () => void }) {
  const [open, setOpen] = useState(false)
  const long = item.text.length > LONG
  return (
    <>
      <div className="ev__head">
        <button type="button" className={on ? 'chip chip--on' : 'chip'} aria-pressed={on} onClick={onToggle}>
          {label}
        </button>
        <h3 className="ev__title">{prettyTitle(item.title)}</h3>
        <p className="ev__sim">Similarity {score(item.dense_score)}</p>
      </div>
      <blockquote className={long && !open ? 'ev__text ev__text--clamped' : 'ev__text'}>{item.text}</blockquote>
      {long && (
        <button type="button" className="link" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? 'Show less' : 'Show the full passage'}
        </button>
      )}
      <p className="ev__source">From document {item.doc_id}</p>
    </>
  )
}

function noteFor(n: number, withheld: boolean): string {
  if (n === 0) return 'No passages were retrieved.'
  const order = n > 1 ? ' They are in the order the retriever ranked them.' : ''
  if (withheld) return `The answer was withheld, so ${n === 1 ? 'this passage is not' : `none of these ${n} passages are`} cited.${order}`
  return `${count(n, 'passage')}.${order}`
}

export function EvidenceList({ evidence, info, selected, onSelect, withheld }: Props) {
  const rows = useRef(new Map<string, HTMLLIElement>())

  useEffect(() => {
    if (!selected) return
    const calm = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    rows.current.get(selected)?.scrollIntoView?.({ block: 'nearest', behavior: calm ? 'auto' : 'smooth' })
  }, [selected])

  return (
    <section className="evidence" aria-labelledby="evidence-title">
      <h2 id="evidence-title" className="section-title">
        {withheld ? 'Passages considered' : 'Evidence'}
      </h2>
      <p className="section-note">{noteFor(evidence.length, withheld)}</p>
      <ol className="ev-list">
        {evidence.map((item) => {
          const on = selected === item.chunk_id
          return (
            <li
              key={item.chunk_id}
              ref={(el) => {
                if (el) rows.current.set(item.chunk_id, el)
                else rows.current.delete(item.chunk_id)
              }}
              className={on ? 'ev ev--on' : 'ev'}
              aria-current={on ? 'true' : undefined}
            >
              <Passage
                item={item}
                label={info.get(item.chunk_id)?.label ?? item.chunk_id}
                on={on}
                onToggle={() => onSelect(on ? null : item.chunk_id)}
              />
            </li>
          )
        })}
      </ol>
    </section>
  )
}
