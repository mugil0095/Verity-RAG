import type { Evidence, Part, QueryResponse, Stats, Step } from '../types'

// Compact responses in the shape /query returns, modelled on real answers from the demo corpus.

export const step = (action: string, over: Partial<Step> = {}): Step => ({
  hop: 0,
  query_used: '',
  n_candidates: 0,
  top_score: 0,
  action,
  ...over,
})

export const passage = (n: number, over: Partial<Evidence> = {}): Evidence => ({
  chunk_id: `d${n}::c0`,
  doc_id: `d${n}`,
  title: 'Normans',
  text: `Passage ${n} text.`,
  dense_score: 0.1,
  ...over,
})

const empty: QueryResponse = {
  question: '',
  answer: null,
  abstained: false,
  grounding_score: null,
  verdict: null,
  claims: [],
  evidence_chunk_ids: [],
  hops_used: 0,
  abstain_reason: null,
  plan: [],
  parts: [],
  trace: [],
  evidence: [],
}

export const FOUNDED = 'When was the Duchy of Normandy founded?'
export const BANANA = 'How many calories are in a banana?'
export const SOURDOUGH = 'How do I bake sourdough bread?'
export const ANSWER = 'The Duchy of Normandy began in 911.'

export const answered: QueryResponse = {
  ...empty,
  question: FOUNDED,
  answer: ANSWER,
  grounding_score: 1,
  verdict: 'grounded',
  claims: [{ claim: ANSWER, semantic_support: 1, lexical_support: 0.9, is_grounded: true }],
  evidence_chunk_ids: ['d1::c0', 'd2::c0'],
  hops_used: 3,
  trace: [
    step('retrieve', { query_used: FOUNDED, n_candidates: 2, top_score: 0.12 }),
    step('generate', { hop: 1, query_used: FOUNDED, n_candidates: 2, top_score: 0.63 }),
    step('answer', { hop: 2, query_used: FOUNDED }),
  ],
  evidence: [passage(1, { title: 'Super_Bowl_50', dense_score: 0.12 }), passage(2, { dense_score: 0.2 })],
}

export const partlyBacked: QueryResponse = {
  ...answered,
  grounding_score: 0.5,
  verdict: 'partially_grounded',
  claims: [
    { claim: ANSWER, semantic_support: 1, lexical_support: 1, is_grounded: true },
    { claim: 'It was ruled from Paris.', semantic_support: 0.2, lexical_support: 0.1, is_grounded: false },
  ],
}

export const withheld: QueryResponse = {
  ...empty,
  question: SOURDOUGH,
  answer: '',
  abstained: true,
  abstain_reason: 'sufficiency',
  hops_used: 2,
  evidence_chunk_ids: ['d5::c0'],
  trace: [
    step('retrieve', { query_used: SOURDOUGH, n_candidates: 1, top_score: 0.04 }),
    step('abstain', { hop: 1, query_used: SOURDOUGH, top_score: 0.04 }),
  ],
  evidence: [passage(5, { title: 'Nikola_Tesla', dense_score: 0.04 })],
}

const answeredPart: Part = {
  sub_question: FOUNDED,
  answer: ANSWER,
  abstained: false,
  abstain_reason: null,
  grounding_score: 1,
  evidence_chunk_ids: ['d1::c0'],
  retriever_steps: [step('retrieve', { query_used: FOUNDED, n_candidates: 1, top_score: 0.12 })],
  verifier_steps: [
    step('generate', { hop: 1, query_used: FOUNDED, n_candidates: 1, top_score: 0.63 }),
    step('answer', { hop: 2, query_used: FOUNDED }),
  ],
}

const withheldPart: Part = {
  sub_question: BANANA,
  answer: null,
  abstained: true,
  abstain_reason: 'sufficiency',
  grounding_score: null,
  evidence_chunk_ids: ['d9::c0'],
  retriever_steps: [step('retrieve', { query_used: BANANA, n_candidates: 1, top_score: 0 })],
  verifier_steps: [step('abstain', { hop: 1, query_used: BANANA })],
}

const secondAnsweredPart: Part = {
  ...answeredPart,
  sub_question: 'What is the basic unit of territorial division in Poland?',
  answer: 'The basic unit is the commune.',
  evidence_chunk_ids: ['d2::c0'],
}

const coordinatorTrace = (parts: number, evidenceCount: number): Step[] => [
  step('plan', { n_candidates: parts }),
  step('merge', { hop: 7, n_candidates: evidenceCount }),
  step('answer', { hop: 8 }),
]

export const bothAnswered: QueryResponse = {
  ...empty,
  question: `${FOUNDED} Also, what is the basic unit of territorial division in Poland?`,
  answer: `${ANSWER} The basic unit is the commune.`,
  grounding_score: 1,
  verdict: 'grounded',
  plan: [FOUNDED, secondAnsweredPart.sub_question],
  parts: [answeredPart, secondAnsweredPart],
  evidence_chunk_ids: ['d1::c0', 'd2::c0'],
  trace: coordinatorTrace(2, 2),
  evidence: [passage(1, { dense_score: 0.12 }), passage(2, { title: 'Warsaw', dense_score: 0.34 })],
}

export const mixed: QueryResponse = {
  ...empty,
  question: `${FOUNDED} Also, ${BANANA.toLowerCase()}`,
  answer: `${ANSWER}\n\nNot answered (insufficient evidence): ${BANANA}`,
  grounding_score: 1,
  verdict: 'grounded',
  claims: [{ claim: ANSWER, semantic_support: 1, lexical_support: 1, is_grounded: true }],
  plan: [FOUNDED, BANANA],
  parts: [answeredPart, withheldPart],
  evidence_chunk_ids: ['d1::c0', 'd9::c0'],
  trace: coordinatorTrace(2, 2),
  evidence: [passage(1, { dense_score: 0.12 }), passage(9, { title: 'Teacher', dense_score: 0 })],
}

export const allWithheld: QueryResponse = {
  ...mixed,
  answer: null,
  abstained: true,
  abstain_reason: 'sufficiency',
  grounding_score: null,
  verdict: null,
  claims: [],
  parts: [withheldPart, { ...withheldPart, sub_question: 'Who is the best guitarist of all time?' }],
}

export const stats = (over: Partial<Stats> = {}): Stats => ({
  index_size: 845,
  reranker_trained: true,
  gate_calibrated: true,
  index_updates_count: 1,
  ...over,
})
