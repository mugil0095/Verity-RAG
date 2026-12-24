import { prettyTitle } from '../labels'

export type ExhibitInfo = { label: string; title: string }
export type ExhibitMap = Map<string, ExhibitInfo>

type Props = {
  ids: string[]
  info: ExhibitMap
  selected: string | null
  onSelect: (id: string | null) => void
  label?: string
}

// One chip per passage a part drew on. Choosing a chip highlights that passage in the evidence list.
export function ExhibitChips({ ids, info, selected, onSelect, label }: Props) {
  const unique = [...new Set(ids)]
  if (unique.length === 0) return <p className="muted">No passages were kept.</p>
  return (
    <div className="chips-row">
      {label && <span className="chips__label">{label}</span>}
      <ul className="chips" aria-label="Passages">
        {unique.map((id) => {
          const entry = info.get(id)
          const on = selected === id
          return (
            <li key={id}>
              <button
                type="button"
                className={on ? 'chip chip--on' : 'chip'}
                aria-pressed={on}
                onClick={() => onSelect(on ? null : id)}
              >
                <span className="chip__label">{entry?.label ?? id}</span>
                {entry && (
                  <>
                    {' '}
                    <span className="chip__title">{prettyTitle(entry.title)}</span>
                  </>
                )}
              </button>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
