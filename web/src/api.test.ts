import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, ask, errorMessage, getStats, ingest } from './api'
import { answered, stats } from './test/fixtures'

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

const stubFetch = (impl: (url: string, init?: RequestInit) => Response | Promise<Response>) => {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => impl(String(input), init))
  vi.stubGlobal('fetch', fn)
  return fn
}

afterEach(() => vi.unstubAllGlobals())

describe('requests', () => {
  it('posts the question as JSON and returns the parsed answer', async () => {
    const fetchMock = stubFetch(() => json(answered))
    await expect(ask('When was the Duchy of Normandy founded?')).resolves.toEqual(answered)

    const [url, init] = fetchMock.mock.calls[0]
    expect(String(url)).toMatch(/\/query$/)
    expect(init?.method).toBe('POST')
    expect(init?.headers).toMatchObject({ 'Content-Type': 'application/json' })
    expect(JSON.parse(String(init?.body))).toEqual({ question: 'When was the Duchy of Normandy founded?' })
  })

  it('reads index status from /stats', async () => {
    const fetchMock = stubFetch(() => json(stats()))
    await expect(getStats()).resolves.toEqual(stats())
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/stats$/)
  })

  it('posts a document to /ingest', async () => {
    const fetchMock = stubFetch(() => json({ doc_id: 'user-1', chunks_added: 2, index_size: 847 }))
    const doc = { doc_id: 'user-1', title: 'Notes', text: 'Some text.' }
    await expect(ingest(doc)).resolves.toEqual({ doc_id: 'user-1', chunks_added: 2, index_size: 847 })
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual(doc)
  })
})

describe('errors', () => {
  it('reads a FastAPI validation error list', async () => {
    stubFetch(() =>
      json({ detail: [{ msg: 'String should have at most 500 characters' }, { msg: 'Field required' }] }, 422),
    )
    const error = await ask('x').catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(422)
    expect((error as ApiError).message).toBe('The API answered 422: String should have at most 500 characters; Field required')
  })

  it('reads a plain-string detail', async () => {
    stubFetch(() => json({ detail: 'Index is empty' }, 503))
    await expect(ask('x')).rejects.toThrow('The API answered 503: Index is empty')
  })

  it('reports the status when the body is not JSON', async () => {
    stubFetch(() => new Response('<html>Bad gateway</html>', { status: 502 }))
    const error = await ask('x').catch((e: unknown) => e)
    expect((error as ApiError).message).toBe('The API answered 502')
    expect((error as ApiError).status).toBe(502)
  })

  it('tells the person how to start the API when it cannot be reached', async () => {
    stubFetch(() => {
      throw new TypeError('Failed to fetch')
    })
    const error = await getStats().catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBeNull()
    expect((error as ApiError).message).toMatch(/^Can't reach the API at .+\. Start it with: uvicorn verityrag\.api:app --port 8000$/)
  })

  it('turns any thrown value into text', () => {
    expect(errorMessage(new Error('boom'))).toBe('boom')
    expect(errorMessage('plain')).toBe('plain')
  })
})
