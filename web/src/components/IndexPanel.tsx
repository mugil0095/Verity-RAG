import { useState, type FormEvent } from 'react'

type Props = {
  busy: boolean
  note: string | null
  onAdd: (title: string, text: string) => Promise<boolean>
}

export function IndexPanel({ busy, note, onAdd }: Props) {
  const [title, setTitle] = useState('')
  const [text, setText] = useState('')

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (await onAdd(title.trim(), text.trim())) {
      setTitle('')
      setText('')
    }
  }

  return (
    <details className="index">
      <summary>Add a document to the index</summary>
      <form className="index__form" onSubmit={submit}>
        <label className="field">
          <span className="field__label">Title</span>
          <input className="field__input" maxLength={200} value={title} onChange={(e) => setTitle(e.target.value)} />
        </label>
        <label className="field">
          <span className="field__label">Text</span>
          <textarea className="field__input" rows={5} maxLength={5000} value={text} onChange={(e) => setText(e.target.value)} />
        </label>
        <div className="index__actions">
          <button className="btn" type="submit" disabled={busy || !title.trim() || !text.trim()}>
            Add document
          </button>
          {note && (
            <p className="index__note" role="status">
              {note}
            </p>
          )}
        </div>
      </form>
    </details>
  )
}
