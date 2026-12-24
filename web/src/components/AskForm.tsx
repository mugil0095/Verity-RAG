import { useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { EXAMPLES } from '../examples'

type Props = { onAsk: (question: string) => void; busy: boolean }

export function AskForm({ onAsk, busy }: Props) {
  const [text, setText] = useState('')
  const box = useRef<HTMLTextAreaElement>(null)

  // Grow with the question so a long one is never clipped.
  useLayoutEffect(() => {
    const el = box.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight + 2}px`
  }, [text])

  const submit = (question: string) => {
    const q = question.trim()
    if (q && !busy) onAsk(q)
  }

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      submit(text)
    }
  }

  return (
    <form
      className="ask"
      onSubmit={(e) => {
        e.preventDefault()
        submit(text)
      }}
    >
      <label htmlFor="question" className="sr-only">
        Question
      </label>
      <div className="ask__row">
        <textarea
          id="question"
          ref={box}
          className="ask__input"
          rows={2}
          maxLength={500}
          value={text}
          placeholder="Ask something the documents might answer"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
        />
        <button className="btn btn--primary" type="submit" disabled={busy || !text.trim()}>
          Ask
        </button>
      </div>
      <ul className="chips" aria-label="Example questions">
        {EXAMPLES.map((ex) => (
          <li key={ex.label}>
            <button
              type="button"
              className="chip"
              disabled={busy}
              onClick={() => {
                setText(ex.question)
                submit(ex.question)
              }}
            >
              {ex.label}
            </button>
          </li>
        ))}
      </ul>
    </form>
  )
}
