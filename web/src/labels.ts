import type { QueryResponse, Step } from './types'

// The checks an answer can stop at, in pipeline order. `abstain_reason` on a response names the
// one that refused; every stage before it must have passed.
export type Stage = 'sufficiency' | 'answerability' | 'grounding' | 'guard'
export type GateState = 'passed' | 'partial' | 'stopped'
export type Gate = { stage: Stage; state: GateState }

export const STAGE_LABEL: Record<Stage, string> = {
  sufficiency: 'Enough evidence',
  answerability: 'Answerable from the documents',
  grounding: 'Claims backed by the evidence',
  guard: 'Reliability guard',
}

const ABSTAIN_COPY: Record<Stage, { title: string; why: string }> = {
  sufficiency: {
    title: 'Not enough evidence',
    why: 'The retrieved passages did not clear the evidence threshold, so no answer was drafted.',
  },
  answerability: {
    title: 'Looks unanswerable',
    why: 'A trained check judged that these documents cannot answer this question.',
  },
  grounding: {
    title: 'Answer not supported',
    why: 'A draft was written, but its claims were not backed by the retrieved passages.',
  },
  guard: {
    title: 'Flagged as unreliable',
    why: 'A trained guard marked the draft as likely wrong, so it was held back.',
  },
}

export function abstainCopy(reason: string | null): { title: string; why: string } {
  if (reason && reason in ABSTAIN_COPY) return ABSTAIN_COPY[reason as Stage]
  return { title: 'Withheld', why: 'The pipeline held the answer back.' }
}

// The grounding score is the share of claims the evidence backs. The pipeline calls it fully
// grounded from 0.99 up and answers from 0.5 up (below that it abstains).
export const FULLY_BACKED = 0.99
const fullyBacked = (grounding: number | null): boolean => grounding === null || grounding >= FULLY_BACKED

// What the response proves about the checks: a stage passed, passed in part, or stopped the answer.
// Stages the response says nothing about (an optional check that may be switched off) are left out.
export function gatesFor(abstained: boolean, reason: string | null, grounding: number | null = null): Gate[] {
  if (!abstained) {
    return [
      { stage: 'sufficiency', state: 'passed' },
      { stage: 'grounding', state: fullyBacked(grounding) ? 'passed' : 'partial' },
    ]
  }
  switch (reason) {
    case 'sufficiency':
      return [{ stage: 'sufficiency', state: 'stopped' }]
    case 'answerability':
      return [{ stage: 'answerability', state: 'stopped' }]
    case 'grounding':
      return [
        { stage: 'sufficiency', state: 'passed' },
        { stage: 'grounding', state: 'stopped' },
      ]
    case 'guard':
      return [
        { stage: 'sufficiency', state: 'passed' },
        { stage: 'grounding', state: 'passed' },
        { stage: 'guard', state: 'stopped' },
      ]
    default:
      return []
  }
}

const ACTION_LABEL: Record<string, string> = {
  plan: 'Split the question',
  retrieve: 'Retrieved passages',
  reformulate: 'Rewrote the query',
  generate: 'Drafted an answer',
  answer: 'Answered',
  abstain: 'Withheld the answer',
  merge: 'Merged the parts',
}

export const actionLabel = (action: string): string => ACTION_LABEL[action] ?? action

export type Summary = { kind: 'answered' | 'partial' | 'withheld'; word: string; detail: string }

export function summarize(r: QueryResponse): Summary {
  if (r.parts.length > 0) {
    const total = r.parts.length
    const answered = r.parts.filter((p) => !p.abstained).length
    if (answered === total) {
      if (r.parts.every((p) => fullyBacked(p.grounding_score))) {
        return { kind: 'answered', word: 'Answered', detail: `All ${total} parts were answered.` }
      }
      return {
        kind: 'partial',
        word: 'Answered, partly backed',
        detail: `All ${total} parts were answered, but some claims are not backed by the evidence. The parts below show which.`,
      }
    }
    if (answered === 0) {
      const c = abstainCopy(r.abstain_reason ?? r.parts[0].abstain_reason)
      return { kind: 'withheld', word: 'Withheld', detail: `None of the ${total} parts could be answered. ${c.title}.` }
    }
    const withheld = r.parts.flatMap((p, i) => (p.abstained ? [i + 1] : []))
    const names = withheld.length === 1 ? `Part ${withheld[0]} was` : `Parts ${withheld.join(' and ')} were`
    return {
      kind: 'partial',
      word: `Answered ${answered} of ${total} parts`,
      detail: `${names} withheld. ${withheld.length === 1 ? 'Its lane explains' : 'Their lanes explain'} why.`,
    }
  }
  if (r.abstained) {
    const c = abstainCopy(r.abstain_reason)
    return { kind: 'withheld', word: 'Withheld', detail: `${c.title}. ${c.why}` }
  }
  const total = r.claims.length
  const backed = r.claims.filter((c) => c.is_grounded).length
  if (!fullyBacked(r.grounding_score)) {
    return {
      kind: 'partial',
      word: 'Answered, partly backed',
      detail: `${backed} of ${total} claims are backed by the evidence. The others are marked below.`,
    }
  }
  const detail =
    total === 0
      ? 'The answer passed the evidence checks.'
      : total === 1
        ? "The answer's one claim is backed by the evidence."
        : `${backed} of ${total} claims are backed by the evidence.`
  return { kind: 'answered', word: 'Answered', detail }
}

export const score = (v: number): string => v.toFixed(2)

export const count = (n: number, noun: string): string => `${n} ${noun}${n === 1 ? '' : 's'}`

// Wikipedia titles arrive as Super_Bowl_50.
export const prettyTitle = (title: string): string => title.replaceAll('_', ' ')

// What a step's numbers mean depends on the step: the agent fills `top_score` with the best
// passage's dense similarity when retrieving and its hybrid score when drafting.
export function stepFacts(s: Step): string {
  switch (s.action) {
    case 'retrieve':
      return `${count(s.n_candidates, 'passage')}, best similarity ${score(s.top_score)}`
    case 'generate':
      return `From ${count(s.n_candidates, 'passage')}, best match ${score(s.top_score)}`
    case 'abstain':
      return s.top_score > 0 ? `Best similarity was only ${score(s.top_score)}` : ''
    case 'plan':
      return `${s.n_candidates} parts`
    case 'merge':
      return `${count(s.n_candidates, 'passage')} combined`
    default:
      return ''
  }
}
