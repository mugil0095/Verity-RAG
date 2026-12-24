import type { Claim } from '../types'
import { Score } from './Meter'
import { StatusIcon } from './StatusIcon'

// Each sentence of the answer, checked against the evidence twice: by meaning and by shared words.
export function Claims({ claims }: { claims: Claim[] }) {
  if (claims.length === 0) return null
  return (
    <section aria-labelledby="claims-title">
      <h2 id="claims-title" className="section-title">
        Claims in the answer
      </h2>
      <p className="section-note">Every sentence is compared with the retrieved passages, by meaning and by shared words.</p>
      <ul className="claims">
        {claims.map((c, i) => (
          <li key={i} className={c.is_grounded ? 'claim' : 'claim claim--unbacked'}>
            <StatusIcon kind={c.is_grounded ? 'ok' : 'stop'} />
            <div className="claim__body">
              <p className="claim__text">{c.claim}</p>
              <p className="claim__state">{c.is_grounded ? 'Backed by the evidence' : 'Not backed by the evidence'}</p>
            </div>
            <div className="claim__scores">
              <Score label="Meaning match" value={c.semantic_support} />
              <Score label="Word match" value={c.lexical_support} />
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}
