import { describe, expect, it } from 'vitest'
import { abstainCopy, actionLabel, count, gatesFor, prettyTitle, score, stepFacts, summarize } from './labels'
import { allWithheld, answered, bothAnswered, mixed, partlyBacked, step, withheld } from './test/fixtures'

describe('gatesFor', () => {
  it('shows both checks as passed for a fully backed answer', () => {
    expect(gatesFor(false, null, 1)).toEqual([
      { stage: 'sufficiency', state: 'passed' },
      { stage: 'grounding', state: 'passed' },
    ])
  })

  it('marks grounding as partial when only some claims are backed', () => {
    expect(gatesFor(false, null, 0.5)).toEqual([
      { stage: 'sufficiency', state: 'passed' },
      { stage: 'grounding', state: 'partial' },
    ])
  })

  it('treats a missing grounding score as passed', () => {
    expect(gatesFor(false, null, null)[1]).toEqual({ stage: 'grounding', state: 'passed' })
  })

  it.each([
    ['sufficiency', [{ stage: 'sufficiency', state: 'stopped' }]],
    ['answerability', [{ stage: 'answerability', state: 'stopped' }]],
    [
      'grounding',
      [
        { stage: 'sufficiency', state: 'passed' },
        { stage: 'grounding', state: 'stopped' },
      ],
    ],
    [
      'guard',
      [
        { stage: 'sufficiency', state: 'passed' },
        { stage: 'grounding', state: 'passed' },
        { stage: 'guard', state: 'stopped' },
      ],
    ],
  ])('names %s as the check that stopped the answer', (reason, expected) => {
    expect(gatesFor(true, reason)).toEqual(expected)
  })

  it('claims nothing about a stop reason it does not know', () => {
    expect(gatesFor(true, null)).toEqual([])
    expect(gatesFor(true, 'something-new')).toEqual([])
  })
})

describe('summarize', () => {
  it('reports how many claims a single answer has backed', () => {
    expect(summarize(answered)).toEqual({
      kind: 'answered',
      word: 'Answered',
      detail: "The answer's one claim is backed by the evidence.",
    })
  })

  it('does not call a partly backed answer fully answered', () => {
    expect(summarize(partlyBacked)).toEqual({
      kind: 'partial',
      word: 'Answered, partly backed',
      detail: '1 of 2 claims are backed by the evidence. The others are marked below.',
    })
  })

  it('explains a withheld answer with the reason from the API', () => {
    const s = summarize(withheld)
    expect(s.kind).toBe('withheld')
    expect(s.word).toBe('Withheld')
    expect(s.detail).toMatch(/^Not enough evidence\. /)
  })

  it('reports a compound question whose parts were all answered', () => {
    expect(summarize(bothAnswered)).toEqual({ kind: 'answered', word: 'Answered', detail: 'All 2 parts were answered.' })
  })

  it('names the withheld part of a mixed compound question', () => {
    expect(summarize(mixed)).toEqual({
      kind: 'partial',
      word: 'Answered 1 of 2 parts',
      detail: 'Part 2 was withheld. Its lane explains why.',
    })
  })

  it('uses plural wording when several parts were withheld', () => {
    const three = { ...mixed, parts: [mixed.parts[0], mixed.parts[1], mixed.parts[1]] }
    expect(summarize(three).detail).toBe('Parts 2 and 3 were withheld. Their lanes explain why.')
  })

  it('reports a compound question with nothing answered as withheld', () => {
    expect(summarize(allWithheld)).toEqual({
      kind: 'withheld',
      word: 'Withheld',
      detail: 'None of the 2 parts could be answered. Not enough evidence.',
    })
  })

  it('flags a compound answer whose parts are answered but not fully backed', () => {
    const loose = { ...bothAnswered, parts: [{ ...bothAnswered.parts[0], grounding_score: 0.5 }, bothAnswered.parts[1]] }
    expect(summarize(loose).kind).toBe('partial')
  })
})

describe('stepFacts', () => {
  it('describes each kind of step with the number that belongs to it', () => {
    expect(stepFacts(step('retrieve', { n_candidates: 6, top_score: 0.121 }))).toBe('6 passages, best similarity 0.12')
    expect(stepFacts(step('generate', { n_candidates: 6, top_score: 0.632 }))).toBe('From 6 passages, best match 0.63')
    expect(stepFacts(step('retrieve', { n_candidates: 1, top_score: 0.5 }))).toBe('1 passage, best similarity 0.50')
    expect(stepFacts(step('plan', { n_candidates: 2 }))).toBe('2 parts')
    expect(stepFacts(step('merge', { n_candidates: 12 }))).toBe('12 passages combined')
  })

  it('reports the best similarity on a withheld step only when there is one', () => {
    expect(stepFacts(step('abstain', { top_score: 0.04 }))).toBe('Best similarity was only 0.04')
    expect(stepFacts(step('abstain'))).toBe('')
  })

  it('has nothing to add for answer and reformulate steps', () => {
    expect(stepFacts(step('answer'))).toBe('')
    expect(stepFacts(step('reformulate'))).toBe('')
  })
})

describe('small helpers', () => {
  it('falls back to a generic message for a stop reason it does not know', () => {
    expect(abstainCopy('something-new').title).toBe('Withheld')
    expect(abstainCopy(null).title).toBe('Withheld')
  })

  it('labels known actions and passes unknown ones through', () => {
    expect(actionLabel('retrieve')).toBe('Retrieved passages')
    expect(actionLabel('brand-new')).toBe('brand-new')
  })

  it('formats scores to two places and titles without underscores', () => {
    expect(score(0.5)).toBe('0.50')
    expect(prettyTitle('Super_Bowl_50')).toBe('Super Bowl 50')
    expect(count(1, 'passage')).toBe('1 passage')
    expect(count(6, 'passage')).toBe('6 passages')
  })
})
