import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import App from './App'
import { EXAMPLES } from './examples'
import * as fx from './test/fixtures'

type Call = { method: string; path: string; body: unknown }
type Handler = (body: unknown) => Response | Promise<Response>

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

// Replaces fetch with a router keyed by "METHOD /path". An unrouted request fails like a dead server.
function stubApi(handlers: Record<string, Handler>): Call[] {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const method = init?.method ?? 'GET'
      const path = new URL(String(input)).pathname
      const body = init?.body ? JSON.parse(String(init.body)) : undefined
      calls.push({ method, path, body })
      const handler = handlers[`${method} ${path}`]
      if (!handler) throw new TypeError(`No stub for ${method} ${path}`)
      return handler(body)
    }),
  )
  return calls
}

const live = (query?: Handler): Record<string, Handler> => ({
  'GET /stats': () => json(fx.stats()),
  ...(query ? { 'POST /query': query } : {}),
})

async function ask(question: string) {
  const user = userEvent.setup()
  await user.type(screen.getByLabelText('Question'), question)
  await user.click(screen.getByRole('button', { name: 'Ask' }))
  return user
}

describe('the page before a question', () => {
  it('shows what the index holds once the API answers', async () => {
    stubApi(live())
    render(<App />)
    expect(await screen.findByText('845 chunks')).toBeInTheDocument()
    expect(screen.getByText('trained')).toBeInTheDocument()
    expect(screen.getByText('calibrated')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'How to read an answer' })).toBeInTheDocument()
  })

  it('keeps Ask disabled until there is a question', async () => {
    stubApi(live())
    render(<App />)
    const button = screen.getByRole('button', { name: 'Ask' })
    expect(button).toBeDisabled()
    await userEvent.setup().type(screen.getByLabelText('Question'), 'Hello?')
    expect(button).toBeEnabled()
  })

  it('warns when the index is empty and says how to load the demo', async () => {
    stubApi({ 'GET /stats': () => json(fx.stats({ index_size: 0 })) })
    render(<App />)
    expect(await screen.findByText(/The index is empty/)).toHaveTextContent('VERITYRAG_PRELOAD=demo')
  })

  it('warns when the evidence check is uncalibrated', async () => {
    stubApi({ 'GET /stats': () => json(fx.stats({ gate_calibrated: false })) })
    render(<App />)
    expect(await screen.findByText(/answers almost any question/)).toHaveTextContent('VERITYRAG_PRELOAD=demo')
  })

  it('stays quiet about calibration when an older API does not report it', async () => {
    stubApi({ 'GET /stats': () => json(fx.stats({ gate_calibrated: undefined })) })
    render(<App />)
    expect(await screen.findByText('845 chunks')).toBeInTheDocument()
    expect(screen.getByText('unknown')).toBeInTheDocument()
    expect(screen.queryByText(/uncalibrated/)).not.toBeInTheDocument()
  })
})

describe('asking a question', () => {
  it('shows the verdict, the checks, the claims and the evidence for an answer', async () => {
    const calls = stubApi(live(() => json(fx.answered)))
    render(<App />)
    await ask(fx.FOUNDED)

    const verdict = await screen.findByRole('region', { name: 'Answered' })
    expect(calls.find((c) => c.path === '/query')?.body).toEqual({ question: fx.FOUNDED })
    expect(within(verdict).getByText("The answer's one claim is backed by the evidence.")).toBeInTheDocument()
    expect(within(verdict).getByText(fx.ANSWER)).toBeInTheDocument()
    expect(within(verdict).getByRole('meter', { name: 'Grounding' })).toHaveAttribute('aria-valuetext', '1.00')

    const checks = within(verdict).getByRole('list', { name: 'Checks this answer went through' })
    expect(within(checks).getByText('Enough evidence')).toBeInTheDocument()
    expect(within(checks).getAllByText('passed')).toHaveLength(2)

    // The claim, its two scores, and the passages with the underscores removed from titles.
    expect(screen.getByText('Backed by the evidence')).toBeInTheDocument()
    expect(screen.getByText('Similarity 0.12')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Super Bowl 50' })).toBeInTheDocument()
    expect(screen.getByText('Retrieved passages')).toBeInTheDocument()
    expect(screen.getByText('From 2 passages, best match 0.63')).toBeInTheDocument()
  })

  it('does not call a partly backed answer fully answered', async () => {
    stubApi(live(() => json(fx.partlyBacked)))
    render(<App />)
    await ask(fx.FOUNDED)

    const verdict = await screen.findByRole('region', { name: 'Answered, partly backed' })
    expect(within(verdict).getByText('only some claims backed')).toBeInTheDocument()
    expect(screen.getByText('Not backed by the evidence')).toBeInTheDocument()
  })

  it('names the check that stopped a withheld answer and calls the passages uncited', async () => {
    stubApi(live(() => json(fx.withheld)))
    render(<App />)
    await ask(fx.SOURDOUGH)

    const verdict = await screen.findByRole('region', { name: 'Withheld' })
    expect(within(verdict).getByText(/Not enough evidence\./)).toBeInTheDocument()
    expect(within(verdict).getByText('stopped the answer')).toBeInTheDocument()
    expect(within(verdict).queryByRole('meter')).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Passages considered' })).toBeInTheDocument()
    expect(screen.getByText(/this passage is not cited/)).toBeInTheDocument()
    expect(screen.getByText('Best similarity was only 0.04')).toBeInTheDocument()
  })

  it('fills the box and asks when an example is chosen', async () => {
    const calls = stubApi(live(() => json(fx.answered)))
    render(<App />)
    const example = EXAMPLES.find((e) => e.label === 'One question')!
    await userEvent.setup().click(screen.getByRole('button', { name: example.label }))

    await screen.findByRole('region', { name: 'Answered' })
    expect(calls.find((c) => c.path === '/query')?.body).toEqual({ question: example.question })
    expect(screen.getByLabelText('Question')).toHaveValue(example.question)
  })

  it('submits on Enter and keeps a line break on Shift+Enter', async () => {
    const calls = stubApi(live(() => json(fx.answered)))
    render(<App />)
    const user = userEvent.setup()
    const box = screen.getByLabelText('Question')

    await user.type(box, 'one{Shift>}{Enter}{/Shift}two')
    expect(box).toHaveValue('one\ntwo')
    expect(calls.filter((c) => c.path === '/query')).toHaveLength(0)

    await user.type(box, '{Enter}')
    await screen.findByRole('region', { name: 'Answered' })
    expect(calls.find((c) => c.path === '/query')?.body).toEqual({ question: 'one\ntwo' })
  })

  it('blocks a second question while one is running', async () => {
    let release!: (r: Response) => void
    stubApi(live(() => new Promise<Response>((resolve) => (release = resolve))))
    render(<App />)
    await ask(fx.FOUNDED)

    expect(await screen.findByRole('status')).toHaveTextContent('Retrieving evidence and checking the answer')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'One question' })).toBeDisabled()

    release(json(fx.answered))
    await screen.findByRole('region', { name: 'Answered' })
    expect(screen.getByRole('button', { name: 'Ask' })).toBeEnabled()
  })

  it('reports an error from the API in words', async () => {
    stubApi(live(() => json({ detail: [{ msg: 'String should have at most 500 characters' }] }, 422)))
    render(<App />)
    await ask(fx.FOUNDED)
    expect(await screen.findByRole('alert')).toHaveTextContent('The API answered 422: String should have at most 500 characters')
  })
})

describe('a question split into parts', () => {
  it('shows one lane per part and says which part was withheld', async () => {
    stubApi(live(() => json(fx.mixed)))
    render(<App />)
    await ask(fx.mixed.question)

    const verdict = await screen.findByRole('region', { name: 'Answered 1 of 2 parts' })
    expect(within(verdict).getByText('Part 2 was withheld. Its lane explains why.')).toBeInTheDocument()
    // The merged answer lives under Coordinator, so the verdict is not a wall of text.
    expect(within(verdict).queryByText(fx.ANSWER)).not.toBeInTheDocument()
    expect(within(verdict).queryByRole('meter')).not.toBeInTheDocument()

    expect(screen.getByRole('heading', { name: 'The question was split into 2 parts' })).toBeInTheDocument()
    const first = screen.getByRole('article', { name: 'Part 1' })
    const second = screen.getByRole('article', { name: 'Part 2' })
    expect(within(first).getByText(fx.FOUNDED)).toBeInTheDocument()
    expect(within(first).getByText('Answered', { selector: 'strong' })).toBeInTheDocument()
    expect(within(first).getByRole('meter', { name: 'Grounding' })).toBeInTheDocument()
    expect(within(second).getByText(fx.BANANA)).toBeInTheDocument()
    expect(within(second).getByText('Withheld', { selector: 'strong' })).toBeInTheDocument()
    expect(within(second).getByText('stopped the answer')).toBeInTheDocument()
    expect(within(second).getByRole('heading', { name: 'Passages considered' })).toBeInTheDocument()
    expect(within(second).getAllByRole('heading', { level: 4 }).map((h) => h.textContent)).toEqual([
      'Retriever',
      'Verifier',
      'Passages considered',
    ])

    expect(screen.getByText('Merged answer')).toBeInTheDocument()
    expect(screen.getByText(/Not answered \(insufficient evidence\)/)).toBeInTheDocument()
  })

  it('shows the plain verdict when every part was answered', async () => {
    stubApi(live(() => json(fx.bothAnswered)))
    render(<App />)
    await ask(fx.bothAnswered.question)

    const verdict = await screen.findByRole('region', { name: 'Answered' })
    expect(within(verdict).getByText('All 2 parts were answered.')).toBeInTheDocument()
    expect(screen.getAllByRole('article')).toHaveLength(2)
  })

  it('shows Withheld when no part could be answered', async () => {
    stubApi(live(() => json(fx.allWithheld)))
    render(<App />)
    await ask(fx.allWithheld.question)

    const verdict = await screen.findByRole('region', { name: 'Withheld' })
    expect(within(verdict).getByText('None of the 2 parts could be answered. Not enough evidence.')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Passages considered', level: 2 })).toBeInTheDocument()
  })

  it('links a lane chip to the passage in the evidence list', async () => {
    stubApi(live(() => json(fx.mixed)))
    render(<App />)
    const user = await ask(fx.mixed.question)
    const second = await screen.findByRole('article', { name: 'Part 2' })

    const chip = within(second).getByRole('button', { name: 'E2 Teacher' })
    expect(chip).toHaveAttribute('aria-pressed', 'false')
    expect(screen.queryByRole('listitem', { current: true })).not.toBeInTheDocument()

    await user.click(chip)
    expect(chip).toHaveAttribute('aria-pressed', 'true')
    const row = screen.getByRole('listitem', { current: true })
    expect(within(row).getByRole('heading', { name: 'Teacher' })).toBeInTheDocument()
    // The same passage's button in the evidence list shows as pressed too.
    expect(within(row).getByRole('button', { name: 'E2' })).toHaveAttribute('aria-pressed', 'true')

    await user.click(chip)
    expect(chip).toHaveAttribute('aria-pressed', 'false')
    expect(screen.queryByRole('listitem', { current: true })).not.toBeInTheDocument()
  })

  it('clears the highlight when a new question is asked', async () => {
    stubApi(live(() => json(fx.answered)))
    render(<App />)
    const user = await ask(fx.FOUNDED)
    await user.click(await screen.findByRole('button', { name: 'E1 Super Bowl 50' }))
    expect(screen.getByRole('listitem', { current: true })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Ask' }))
    await screen.findByRole('region', { name: 'Answered' })
    expect(screen.queryByRole('listitem', { current: true })).not.toBeInTheDocument()
  })
})

describe('when the API is down', () => {
  it('says so, tells the person how to start it, and recovers on Check again', async () => {
    stubApi({})
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveTextContent(/Can't reach the API at .+uvicorn verityrag\.api:app --port 8000/)
    expect(screen.getByText(/The API is unreachable/)).toBeInTheDocument()

    stubApi(live())
    await userEvent.setup().click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByText('845 chunks')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('shows one banner when a question fails while the API is already known to be down', async () => {
    stubApi({})
    render(<App />)
    await screen.findByRole('alert')
    await ask(fx.FOUNDED)
    expect(await screen.findByRole('button', { name: 'Ask' })).toBeEnabled()
    expect(screen.getAllByRole('alert')).toHaveLength(1)
  })

  it('updates the status line when a question fails because the API went away', async () => {
    stubApi({ 'GET /stats': () => json(fx.stats()) })
    render(<App />)
    await screen.findByText('845 chunks')
    stubApi({})
    await ask(fx.FOUNDED)
    expect(await screen.findByText(/The API is unreachable/)).toBeInTheDocument()
    expect(screen.getAllByRole('alert')).toHaveLength(1)
  })

  it('shows the same message when a question fails', async () => {
    stubApi({ 'GET /stats': () => json(fx.stats()) })
    render(<App />)
    await ask(fx.FOUNDED)
    expect(await screen.findByRole('alert')).toHaveTextContent(/Can't reach the API/)
  })
})

describe('adding a document', () => {
  it('posts it, reports the result, clears the form and refreshes the count', async () => {
    let reads = 0
    const calls = stubApi({
      'GET /stats': () => json(fx.stats({ index_size: reads++ === 0 ? 845 : 846 })),
      'POST /ingest': () => json({ doc_id: 'user-1', chunks_added: 1, index_size: 846 }),
    })
    render(<App />)
    await screen.findByText('845 chunks')

    const user = userEvent.setup()
    await user.click(screen.getByText('Add a document to the index'))
    await user.type(screen.getByLabelText('Title'), 'My notes')
    await user.type(screen.getByLabelText('Text'), 'Some text.')
    await user.click(screen.getByRole('button', { name: 'Add document' }))

    expect(await screen.findByText('Added 1 chunk. The index now has 846.')).toBeInTheDocument()
    expect(await screen.findByText('846 chunks')).toBeInTheDocument()
    const post = calls.find((c) => c.path === '/ingest')!
    expect(post.body).toMatchObject({ title: 'My notes', text: 'Some text.' })
    expect((post.body as { doc_id: string }).doc_id).toMatch(/^user-\d+$/)
    expect(screen.getByLabelText('Title')).toHaveValue('')
    expect(screen.getByLabelText('Text')).toHaveValue('')
  })

  it('keeps what was typed when the API refuses the document', async () => {
    stubApi({
      'GET /stats': () => json(fx.stats()),
      'POST /ingest': () => json({ detail: 'text too long' }, 422),
    })
    render(<App />)
    await screen.findByText('845 chunks')

    const user = userEvent.setup()
    await user.click(screen.getByText('Add a document to the index'))
    await user.type(screen.getByLabelText('Title'), 'My notes')
    await user.type(screen.getByLabelText('Text'), 'Some text.')
    await user.click(screen.getByRole('button', { name: 'Add document' }))

    expect(await screen.findByText('The API answered 422: text too long')).toBeInTheDocument()
    expect(screen.getByLabelText('Title')).toHaveValue('My notes')
  })
})
