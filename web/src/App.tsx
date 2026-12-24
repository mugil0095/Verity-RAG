import { useCallback, useMemo, useState } from 'react'
import { API_BASE, ask, errorMessage } from './api'
import { AskForm } from './components/AskForm'
import { Claims } from './components/Claims'
import { EvidenceList } from './components/EvidenceList'
import type { ExhibitMap } from './components/ExhibitChips'
import { IndexPanel } from './components/IndexPanel'
import { PlanLanes } from './components/PlanLanes'
import { StepList } from './components/StepList'
import { Verdict } from './components/Verdict'
import type { QueryResponse } from './types'
import { useIndex } from './useIndex'

type Phase =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'error'; message: string }
  | { kind: 'done'; result: QueryResponse }

type IndexState = ReturnType<typeof useIndex>

const PRELOAD = <code>VERITYRAG_PRELOAD=demo</code>

function Status({ index }: { index: IndexState }) {
  if (index.down) {
    return (
      <p className="status status--down">
        The API is unreachable{' '}
        <button type="button" className="link" onClick={index.refresh}>
          Check again
        </button>
      </p>
    )
  }
  const stats = index.stats
  if (!stats) return <p className="status">Connecting to the API</p>
  const gate = stats.gate_calibrated === undefined ? 'unknown' : stats.gate_calibrated ? 'calibrated' : 'uncalibrated'
  return (
    <dl className="status">
      <div>
        <dt>Index</dt>
        <dd>{stats.index_size} chunks</dd>
      </div>
      <div>
        <dt>Reranker</dt>
        <dd>{stats.reranker_trained ? 'trained' : 'not trained'}</dd>
      </div>
      <div>
        <dt>Evidence check</dt>
        <dd>{gate}</dd>
      </div>
    </dl>
  )
}

function Notice({ index }: { index: IndexState }) {
  if (index.down) {
    return (
      <p className="notice notice--bad" role="alert">
        {index.down}
      </p>
    )
  }
  const stats = index.stats
  if (!stats) return null
  if (stats.index_size === 0) {
    return (
      <p className="notice">
        The index is empty, so every question will be withheld. Start the API with {PRELOAD} to load the demo corpus, or add a
        document below.
      </p>
    )
  }
  if (stats.gate_calibrated === false) {
    return (
      <p className="notice">
        The evidence check is uncalibrated, so this index answers almost any question it has a passage for. Start the API with{' '}
        {PRELOAD} to calibrate it on the demo corpus.
      </p>
    )
  }
  return null
}

function Results({ result, selected, onSelect }: { result: QueryResponse; selected: string | null; onSelect: (id: string | null) => void }) {
  const info: ExhibitMap = useMemo(
    () => new Map(result.evidence.map((e, i) => [e.chunk_id, { label: `E${i + 1}`, title: e.title }])),
    [result],
  )
  const split = result.parts.length > 0
  const shared = { info, selected, onSelect }
  return (
    <div className="results">
      <Verdict result={result} {...shared} />
      {split && <PlanLanes result={result} {...shared} />}
      <div className="split">
        <div className="split__main">
          {!split && (
            <section aria-labelledby="how-title">
              <h2 id="how-title" className="section-title">
                How it worked
              </h2>
              <StepList steps={result.trace} question={result.question} />
            </section>
          )}
          <Claims claims={result.claims} />
        </div>
        <EvidenceList evidence={result.evidence} withheld={result.abstained} {...shared} />
      </div>
    </div>
  )
}

export default function App() {
  const index = useIndex()
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' })
  const [selected, setSelected] = useState<string | null>(null)

  // The form disables itself while a question is running, so answers never arrive out of order.
  const { refresh } = index
  const onAsk = useCallback(
    async (question: string) => {
      setPhase({ kind: 'loading' })
      setSelected(null)
      try {
        setPhase({ kind: 'done', result: await ask(question) })
      } catch (e) {
        setPhase({ kind: 'error', message: errorMessage(e) })
        refresh() // a failed question may mean the API went away; update the status line
      }
    },
    [refresh],
  )

  return (
    <div className="page">
      <header className="masthead">
        <div className="brand">
          <h1 className="brand__name">VerityRAG</h1>
          <p className="brand__tag">Answers that show their evidence, or say they can&apos;t.</p>
        </div>
        <Status index={index} />
      </header>

      <main>
        <AskForm onAsk={onAsk} busy={phase.kind === 'loading'} />
        <Notice index={index} />

        <div className="stage" aria-live="polite" aria-busy={phase.kind === 'loading'}>
          {phase.kind === 'idle' && (
            <section className="intro" aria-labelledby="intro-title">
              <h2 id="intro-title" className="section-title">
                How to read an answer
              </h2>
              <p>
                VerityRAG checks that the documents hold enough evidence before it drafts an answer, then checks that every claim in
                the draft is backed by that evidence. When a check fails it withholds the answer and names the check.
              </p>
              <p>
                A question with more than one part is split first. Each part gets its own retriever and verifier, and the page shows
                what each one did.
              </p>
            </section>
          )}
          {phase.kind === 'loading' && (
            <p className="loading" role="status">
              Retrieving evidence and checking the answer
            </p>
          )}
          {phase.kind === 'error' && phase.message !== index.down && (
            <p className="notice notice--bad" role="alert">
              {phase.message}
            </p>
          )}
          {phase.kind === 'done' && <Results result={phase.result} selected={selected} onSelect={setSelected} />}
        </div>
      </main>

      <footer className="footer">
        <IndexPanel busy={index.busy} note={index.note} onAdd={index.addDocument} />
        <p className="footer__links">
          <a href={`${API_BASE}/docs`}>API documentation</a>
        </p>
      </footer>
    </div>
  )
}
