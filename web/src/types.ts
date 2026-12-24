// Mirrors the pydantic models in src/verityrag/api.py. Change them together.

export type Step = {
  hop: number
  query_used: string
  n_candidates: number
  top_score: number
  action: string
}

export type Claim = {
  claim: string
  semantic_support: number
  lexical_support: number
  is_grounded: boolean
}

export type Evidence = {
  chunk_id: string
  doc_id: string
  title: string
  text: string
  dense_score: number
}

export type Part = {
  sub_question: string
  answer: string | null
  abstained: boolean
  abstain_reason: string | null
  grounding_score: number | null
  evidence_chunk_ids: string[]
  retriever_steps: Step[]
  verifier_steps: Step[]
}

export type QueryResponse = {
  question: string
  answer: string | null
  abstained: boolean
  grounding_score: number | null
  verdict: 'grounded' | 'partially_grounded' | 'ungrounded' | null
  claims: Claim[]
  evidence_chunk_ids: string[]
  hops_used: number
  abstain_reason: string | null
  plan: string[]
  parts: Part[]
  trace: Step[]
  evidence: Evidence[]
}

export type Stats = {
  index_size: number
  reranker_trained: boolean
  // Absent on an API older than the one that added it; treat undefined as unknown.
  gate_calibrated?: boolean
  index_updates_count: number
}

export type NewDocument = { doc_id: string; title: string; text: string }

export type IngestResult = { doc_id: string; chunks_added: number; index_size: number }
