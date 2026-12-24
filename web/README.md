# VerityRAG web

A Vite, React 19 and TypeScript page over the FastAPI service in `src/verityrag/api.py`. It sends a question to `/query` and draws the answer or the refusal next to the evidence the pipeline used.

Start the API with the demo corpus loaded, then the page:

```bash
VERITYRAG_PRELOAD=demo uvicorn verityrag.api:app --port 8000
cd web && npm install && npm run dev      # http://localhost:5173
```

On Windows `cmd`, set the variable on its own line (`set VERITYRAG_PRELOAD=demo`) and then run `uvicorn`. `npm run dev` and `npm run build` need Node 20.19 or later. The tests need Node 22.22.2 or later, or 24.15 or later (jsdom 31 sets that floor).

`VERITYRAG_PRELOAD=demo` ingests `data/corpus.json` (620 documents, 845 chunks), trains the reranker and calibrates the sufficiency gate on 60 answerable and 60 unanswerable questions. That takes about 7 seconds. Without it the API starts with an empty, uncalibrated index and the page says so. Calibration closes part of the gap. On the 62 off-topic questions in `data/agent_eval/probes.json`, the uncalibrated gate withholds 0 and the calibrated gate withholds 36. Of the 26 that still come back grounded, "Who won the 2018 football World Cup?" is answered from a Super Bowl 50 passage and "Who is the best guitarist of all time?" from a passage on computational complexity. Questions about a topic the corpus covers that ask for a fact it lacks (Tesla's blood type, for example) get through most often: the calibrated gate withholds 3 of 22.

The dev server calls the API at `http://localhost:8000`, which the API allows as a CORS origin. Set `VITE_API_URL` to aim it elsewhere. `npm run build` writes `web/dist`, and the API serves that folder at `/ui/` when it exists, so one process can host both. `VERITYRAG_WEB_DIST` points the API at a different folder.

Each part of the page reads one slice of the `/query` response:

| On the page | Response fields |
|---|---|
| Verdict word and sentence | `abstained`, `abstain_reason`, `grounding_score`, `claims`, `parts` |
| Checks (passed, stopped) | `abstained`, `abstain_reason`, `grounding_score` |
| One lane per part, Retriever and Verifier steps | `plan`, `parts[].retriever_steps`, `parts[].verifier_steps` |
| How it worked, Coordinator | `trace` |
| Claims, with meaning and word match | `claims[]` |
| Evidence list and E1 to En chips | `evidence[]`, `evidence_chunk_ids` |

The checks list shows only what a response proves. An answer proves that sufficiency and grounding passed. A refusal proves that the check named in `abstain_reason` stopped it, and that the checks before it in pipeline order passed. The optional answerability and guard checks appear only when one of them stops an answer, because a response does not say whether they were switched on.

Similarity is printed as a number with no bar. The default embedder hashes words, so a short question scores roughly 0.1 to 0.3 against a paragraph that answers it, and a bar on a 0 to 1 scale would read as a poor match.

`npm test` runs the Vitest suite against a stubbed `fetch`, `npm run lint` runs oxlint, and `npm run build` type-checks before it bundles. CI runs all three on Node 22.
