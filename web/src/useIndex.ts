import { useCallback, useEffect, useState } from 'react'
import { errorMessage, getStats, ingest } from './api'
import type { Stats } from './types'

// Everything about the live index: its size and checks, whether the API is reachable, and adding to it.
export function useIndex() {
  const [stats, setStats] = useState<Stats | null>(null)
  const [down, setDown] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  // Bumping this asks the effect below to read /stats again.
  const [reads, setReads] = useState(0)

  useEffect(() => {
    let current = true
    getStats().then(
      (s) => {
        if (!current) return
        setStats(s)
        setDown(null)
      },
      (e: unknown) => {
        if (!current) return
        setStats(null)
        setDown(errorMessage(e))
      },
    )
    return () => {
      current = false
    }
  }, [reads])

  const refresh = useCallback(() => setReads((n) => n + 1), [])

  const addDocument = useCallback(
    async (title: string, text: string): Promise<boolean> => {
      setBusy(true)
      setNote(null)
      try {
        const added = await ingest({ doc_id: `user-${Date.now()}`, title, text })
        setNote(`Added ${added.chunks_added} chunk${added.chunks_added === 1 ? '' : 's'}. The index now has ${added.index_size}.`)
        refresh()
        return true
      } catch (e) {
        setNote(errorMessage(e))
        return false
      } finally {
        setBusy(false)
      }
    },
    [refresh],
  )

  return { stats, down, busy, note, refresh, addDocument }
}
