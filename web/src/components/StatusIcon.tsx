export type StatusKind = 'ok' | 'partial' | 'stop'

// A filled disc with a glyph: a check when the answer stood, an exclamation mark when only part of
// it did, a bar (no entry) when it was withheld. The shape carries the meaning; colour backs it up.
export function StatusIcon({ kind, size = 20 }: { kind: StatusKind; size?: number }) {
  return (
    <svg
      className={`status-icon status-icon--${kind}`}
      width={size}
      height={size}
      viewBox="0 0 20 20"
      aria-hidden="true"
      focusable="false"
    >
      <circle className="status-icon__disc" cx="10" cy="10" r="10" />
      {kind === 'ok' && <path d="M5.6 10.4l3 3 5.8-6.4" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />}
      {kind === 'partial' && (
        <>
          <path d="M10 5.2v6.2" strokeWidth="2.2" strokeLinecap="round" />
          <path d="M10 14.6h.01" strokeWidth="2.6" strokeLinecap="round" />
        </>
      )}
      {kind === 'stop' && <path d="M5.5 10h9" strokeWidth="2.2" strokeLinecap="round" />}
    </svg>
  )
}
