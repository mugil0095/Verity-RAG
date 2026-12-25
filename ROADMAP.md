# Roadmap

Backlog for ongoing work, checked off as items land.

## Status
- Run the live tier comparison (command in the README's "Comparing LLMs
  on hallucination") and add its table to the README.
- React UI over `api.py` showing the plan, each agent's steps, the
  evidence and the abstain reason.
- Try a gate check calibrated on rewritten evidence. Over 20 splits query
  rewriting rescues 45 answers and gives up 93 refusals.
- Compare a trained detector (LettuceDetect, MIT) with the grounding check, on
  RAGTruth QA and on answers over this corpus. Exact-token rules add under 4
  points of catches on RAGTruth, so they aren't the fix.

## Log

**2026-08-15** — Core pipeline built (chunking, hybrid retrieval,
LightGBM reranker, agentic loop, grounding, extractive generation,
streaming ingestion, calibrated sufficiency gate, FastAPI + Streamlit,
eval harness). Fixed a reformulation-drift bug (guard 9.3%→77.3%) and
O(n²) bulk ingestion (61s→2.7s).

**2026-08-16** — Added `SentenceTransformerEmbedder`. Fixed two Windows
OpenMP crashes. Real-embeddings eval: guard 73.3%→84%, coverage 96%→88%.

**2026-08-17** — Fixed two real memory bugs. Latency 150ms→57ms.

**2026-08-18** — Fixed a grounding-checker bug (0.967→1.0). Fixed CI
(wrong branch name); branch protection enabled.

**2026-08-19** — Diagnosed the coverage regression: sufficiency gate is
the bottleneck, not retrieval.

**2026-08-20** — Investigated 6 gate/retrieval hypotheses (most ruled
out). Built real LLM generation (Anthropic + Gemini) — fixed 3 real bugs
from live API calls (404/503/daily-quota). First real run: guard 100%,
coverage 50% (a genuine retrieval miss, not paraphrasing).

**2026-08-21** — Built the Elasticsearch swap with genuine incremental
indexing. Found + fixed a real tokenizer bug this way (~5pp guard
impact). Not yet faster than the default at this corpus's size (845
chunks).

**2026-08-22** — Re-verified numbers post-tokenizer-fix (real embeddings
guard 82.7%→96%). Tried + reverted a gate feature (real effect, but net-
harmful once inspected). Found a real ~15% real-embeddings latency
improvement (not adopted as the default — see README).

**2026-08-25** — Closed out the sufficiency-gate investigation for good
(54 failures, statistically significant per-feature but genuinely
probabilistic at the margin — not a missing signal). Ruled out the last
hybrid-ranking hypothesis. Load-tested concurrency for real (zero
errors). Deployed live to Streamlit Community Cloud, which surfaced and
fixed several real deployment-specific issues: shared pipeline singleton
for capacity, `usage_tracker.py` (GitHub-backed input logging), input
size limits, a reset-confirmation checkbox, a second memory fix on the
streaming-demo tab. Added a live extractive-vs-LLM comparison to the Ask
tab. Fixed a bare-`pytest` test-discovery bug (renamed
`concurrent_load_test.py` → `concurrent_load_check.py`,
`testpaths` added to `pyproject.toml`).

**2026-09-04** — Fixed two real CI failures neither reproducible without
care: a test-timing bug in the Reset test (`AppTest` checks a widget's
`disabled` state against the last completed run, not a pending one).
A second, LLM-comparison-test failure couldn't be reproduced locally
despite trying multiple `streamlit`/`google-genai` versions — made the
tests more diagnostic and pinned both dependencies as a hardening
measure, honestly not a confirmed fix for that specific failure.

**2026-10-17** — Added Verity-Guard (optional, off by default): a learned
hallucination detector (AUROC 0.635→0.891 on RAGTruth+HaluEval) and a
SQuAD 2.0 answerability gate (unanswerable abstention 77%→93% at
threshold 0.90, coverage 93%→85%). The learned guard did NOT help with a
real LLM generator (AUROC 0.535), documented as a negative result.
Open: the in-distribution retrain on LLM-generated answers was not
finished; model weights are not published (rebuild via `scripts/`).

**2026-12-24** — `hallucination_eval` takes Claude and Gemini tiers
(Fable 5.2, Opus 5.6, Sonnet 5.6, Gemini 4 Argon, 3.8 Flash), prices each
run from billed tokens and caps spend per model. The Claude 5.6 models
always think, so `anthropic_complete_fn` joins text blocks and sends
`effort` instead of reading `content[0]` under `max_tokens=512`.
`gemini-3.6-flash`, the old default, is a deprecated alias of 3.8 Flash.
The Ask tab can pick a model; paid ones are opt-in and limited per day and
per session.

**2026-12-24** — Added `verityrag.agent_eval`: nine suites graded by code,
a committed baseline and a CI gate. On 75 answerable and 75 unanswerable
held-out questions, the grounding check missed every one-word edit it was
given and 2 of 22 missing-fact probes were refused. The agent itself is
unchanged.

**2026-12-25** — Added `scripts/split_sensitivity.py`. The first reading of
the rewrite ablation (8 refusals lost, nothing rescued) came from seed 13,
one of 4 splits in 20 where rewriting rescues no answer. The guard rate
runs from 46/75 to 67/75 across splits.

**2026-12-25** — Ran the grounding check on RAGTruth's real model answers
(`scripts/grounding_ragtruth.py`). The check had been counting list numbers
as unsupported claims. With that fixed it refuses 30.9% of
clean test answers (was 38.0%) and 55.0% of those with an unsupported span
(was 73.1%), so detection did not improve. The Streamlit demo now gives the
right reason for a refused draft and shows it.
