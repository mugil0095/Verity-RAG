"""
Evaluation harness -- runs the full pipeline against the real corpus built
from SQuAD (data/build_corpus.py) and reports the metrics that matter for a
trustworthy RAG system.

Methodology note: the labeled answerable/unanswerable questions are split
into a calibration set (used to fit the sufficiency classifier,
sufficiency.py) and a disjoint test set (used only for the reported metrics
below). Reporting numbers on the same examples used to fit the classifier
would overstate performance -- this split exists specifically to avoid that.

Metrics:
  - coverage_rate: of real, answerable TEST questions, fraction attempted
    (not wrongly abstained)
  - keyword_hit_rate: of attempted answers, fraction containing the gold
    answer text (a rough, automatic correctness proxy -- not a substitute
    for human/LLM-graded eval, but a real, zero-dependency signal)
  - avg_grounding_score: average faithfulness score on attempted answers
  - hallucination_guard_rate: of TEST questions from topics never ingested,
    fraction correctly abstained rather than answered -- the headline
    hallucination-guard metric
  - latency p50/p95

Run with: python -m verityrag.eval
Run with real neural embeddings instead of the default hashed ones:
         python -m verityrag.eval --real-embeddings
         (needs `pip install sentence-transformers` + internet access for
         the one-time model download -- see embedding.py)
Run with a real LLM generator instead of the default extractive one:
         python -m verityrag.eval --real-llm anthropic
         (no ongoing free tier -- small starter credit only; needs
         `pip install anthropic` + ANTHROPIC_API_KEY -- see llm_providers.py)
         python -m verityrag.eval --real-llm gemini
         (genuine free tier, no card required; needs
         `pip install google-genai` + GEMINI_API_KEY -- see llm_providers.py)
Both together:
         python -m verityrag.eval --real-embeddings --real-llm gemini
Cap how many test questions get sent to the LLM (per class -- e.g. 8 means
at most 8 answerable + 8 unanswerable, not 8 total), for when a real
daily API quota makes the full ~150-question test set infeasible in one
day (measured directly in practice: 20 requests/day for a brand-new
free-tier model on a real account):
         python -m verityrag.eval --real-llm gemini --max-test-questions 8
Pick the model (default: gemini-3.8-flash):
         python -m verityrag.eval --real-llm gemini --llm-model gemini-4-argon --max-test-questions 8
         python -m verityrag.eval --real-llm anthropic --llm-model claude-opus-5-6 --max-test-questions 8
Compare models on hallucination specifically (separates gate / model /
grounding, caches every reply): python -m verityrag.hallucination_eval
"""
from __future__ import annotations

import os
# Must happen before ANY of this module's own imports below, not just before
# SentenceTransformerEmbedder gets constructed later -- `from .pipeline import
# VerityRAGPipeline` a few lines down already pulls in LightGBM (via
# reranker.py), and LightGBM's native thread pool needs to see this at ITS
# OWN import/init time, not whenever the embedder happens to be built.
#
# Two real, reproducible Windows crashes led here, in this order:
#  1. STATUS_ACCESS_VIOLATION (0xC0000005) the moment sentence-transformers/
#     torch loaded, because MKL-linked numpy/scikit-learn/LightGBM and torch
#     each bundle their own OpenMP runtime, and loading two into one process
#     can abort outright rather than warn. KMP_DUPLICATE_LIB_OK=TRUE is
#     PyTorch's own documented workaround for that.
#  2. A second, similar-looking crash that only showed up ~100+ questions
#     into the real eval's query loop -- which alternates torch (embed) and
#     LightGBM (rerank) calls on every single question -- but never showed
#     up in isolated testing that used torch alone. That pattern points to
#     runtime thread-pool contention BETWEEN the two OpenMP runtimes, not
#     just the load-time conflict #1 already covers. Forcing single-threaded
#     BLAS/OpenMP execution removes the contention rather than racing it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .embedding import Embedder
from .generation import AnswerGenerator
from .indexing import LexicalIndex
from .pipeline import VerityRAGPipeline

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _load(name: str):
    with open(DATA_DIR / name) as f:
        return json.load(f)


def _split(items: list, calib_fraction: float, seed: int) -> tuple[list, list]:
    items = list(items)
    random.Random(seed).shuffle(items)
    n_calib = max(1, int(len(items) * calib_fraction))
    return items[:n_calib], items[n_calib:]


@dataclass
class EvalSetup:
    """Everything run_eval() builds before it starts asking test questions.
    Shared with hallucination_eval.py so that module is GUARANTEED the same
    corpus, the same calibration/test split (seed 13), and the same trained
    reranker/gate as the headline eval numbers -- a copy of these steps
    could drift (a different seed or split would silently make the two
    sets of numbers incomparable)."""
    pipeline: VerityRAGPipeline
    corpus_size: int
    ingest_time: float
    calibrated: bool
    calib_pos: list
    calib_neg: list
    test_pos: list
    test_neg: list


def build_eval_setup(use_reranker: bool = True, calibrate: bool = True, verbose: bool = True,
                     embedder: Embedder | None = None, generator: AnswerGenerator | None = None,
                     lexical_index: LexicalIndex | None = None,
                     answer_guard=None, answerability=None) -> EvalSetup:
    corpus = _load("corpus.json")
    eval_answerable = _load("eval_answerable.json")
    eval_unanswerable = _load("eval_unanswerable.json")

    calib_pos, test_pos = _split(eval_answerable, calib_fraction=0.5, seed=13)
    calib_neg, test_neg = _split(eval_unanswerable, calib_fraction=0.5, seed=13)

    pipeline = VerityRAGPipeline(embedder=embedder, generator=generator, lexical_index=lexical_index,
                                 answer_guard=answer_guard, answerability=answerability)

    t0 = time.time()
    pipeline.ingest_documents(corpus)
    ingest_time = time.time() - t0
    if verbose:
        print(f"Ingested {len(corpus)} docs -> {pipeline.index.size()} chunks in {ingest_time:.2f}s")

    if use_reranker:
        t0 = time.time()
        trained = pipeline.train_reranker(n_queries=300)
        if verbose:
            print(f"Reranker trained: {trained} ({time.time() - t0:.2f}s)")

    calibrated = False
    if calibrate:
        t0 = time.time()
        calibrated = pipeline.calibrate_sufficiency(
            answerable_questions=[q["question"] for q in calib_pos],
            unanswerable_questions=[q["question"] for q in calib_neg],
        )
        if verbose:
            print(f"Sufficiency gate calibrated: {calibrated} "
                  f"(on {len(calib_pos)} pos / {len(calib_neg)} neg calibration examples, "
                  f"{time.time() - t0:.2f}s)")

    return EvalSetup(pipeline=pipeline, corpus_size=len(corpus), ingest_time=ingest_time,
                     calibrated=calibrated, calib_pos=calib_pos, calib_neg=calib_neg,
                     test_pos=test_pos, test_neg=test_neg)


def run_eval(use_reranker: bool = True, calibrate: bool = True, verbose: bool = True,
             embedder: Embedder | None = None, generator: AnswerGenerator | None = None,
             lexical_index: LexicalIndex | None = None,
             max_test_questions: int | None = None, llm_model: str | None = None,
             answer_guard=None, answerability=None) -> dict:
    """`embedder`: defaults to None, which lets VerityRAGPipeline use its own
    default (HashingEmbedder -- fast, no dependencies, no network). Pass an
    explicit embedder (e.g. SentenceTransformerEmbedder()) to evaluate real
    embedding quality instead -- this is the intended way to measure that
    upgrade's actual impact on coverage/hallucination-guard, rather than
    changing the pipeline's global default (see ROADMAP.md).

    `generator`: same idea, for the answer generator. Defaults to None,
    which lets VerityRAGPipeline use ExtractiveGenerator (grounded by
    construction -- can't hallucinate). Pass an LLMGenerator (see
    generation.py, llm_providers.py) to measure a REAL generator's actual
    hallucination-guard/grounding behavior instead of the structurally-safe
    default -- this is the only way to see the grounding checker catch a
    genuine hallucination rather than a synthetic unit-test one.

    `lexical_index`: same idea again, for the lexical (BM25) index.
    Defaults to None, which lets LiveIndex use the rank_bm25-based
    LexicalIndex (indexing.py) -- no incremental indexing API, full
    rebuild on every add. Pass an ElasticsearchLexicalIndex
    (elasticsearch_index.py) to measure whether swapping it in changes
    any eval numbers at all (it shouldn't -- both are BM25-family scoring
    -- but "shouldn't" isn't "confirmed" until this is actually run).
    Needs a real, running Elasticsearch instance -- see README "Swapping
    in Elasticsearch".

    `max_test_questions`: caps how many TEST questions get queried, per
    class (answerable/unanswerable) -- e.g. 8 means at most 8 answerable +
    8 unanswerable, 16 total, not 8 total. Only affects the measurement
    loop -- calibration is untouched and uses its own full split regardless,
    since calibrate_sufficiency() never calls the generator at all (only
    hybrid_retrieve + feature extraction), so it costs nothing against an
    LLM API quota either way. Added specifically because a real free-tier
    daily quota measured directly in practice (20 requests/day for a
    brand-new model on a real account) makes the full ~150-question test
    set genuinely infeasible in one day -- this is how to get a real,
    honestly-labeled PARTIAL measurement instead of no measurement at all.
    A smaller sample is less statistically precise than the full set, and
    the report says so explicitly when this is used (see partial_sample
    field below) -- this is not a substitute for the full numbers, it's
    the realistic option a hard quota actually leaves available.

    `llm_model`: label only -- recorded in the report so a saved result says
    which model produced it. The model itself is chosen when the generator
    is built (see --llm-model below); this function never calls it directly."""
    setup = build_eval_setup(use_reranker=use_reranker, calibrate=calibrate, verbose=verbose,
                             embedder=embedder, generator=generator, lexical_index=lexical_index,
                             answer_guard=answer_guard, answerability=answerability)
    pipeline, calibrated, ingest_time = setup.pipeline, setup.calibrated, setup.ingest_time
    calib_pos, calib_neg, test_pos, test_neg = setup.calib_pos, setup.calib_neg, setup.test_pos, setup.test_neg

    full_test_pos_size, full_test_neg_size = len(test_pos), len(test_neg)
    if max_test_questions is not None:
        test_pos = test_pos[:max_test_questions]
        test_neg = test_neg[:max_test_questions]

    # ---- answerable TEST questions (disjoint from calibration set) ----
    attempted, wrongly_abstained, keyword_hits, grounding_scores, latencies = 0, 0, 0, [], []
    reasons_pos, reasons_neg = {}, {}
    for item in test_pos:
        t0 = time.time()
        result = pipeline.query(item["question"])
        latencies.append(time.time() - t0)
        if result.abstained:
            wrongly_abstained += 1
            reasons_pos[result.abstain_reason] = reasons_pos.get(result.abstain_reason, 0) + 1
            continue
        attempted += 1
        grounding_scores.append(result.grounding.overall_score)
        if item["gold_answer"].lower() in (result.answer or "").lower():
            keyword_hits += 1

    # ---- held-out (unanswerable) TEST questions ----
    correctly_abstained = 0
    for item in test_neg:
        result = pipeline.query(item["question"])
        if result.abstained:
            correctly_abstained += 1
            reasons_neg[result.abstain_reason] = reasons_neg.get(result.abstain_reason, 0) + 1

    report = {
        "embedder": type(pipeline.embedder).__name__,
        "generator": pipeline.generator.name,
        "llm_model": llm_model,
        "lexical_index": type(pipeline.index.lexical_index).__name__,
        "corpus_docs": setup.corpus_size,
        "corpus_chunks": pipeline.index.size(),
        "ingest_time_sec": round(ingest_time, 3),
        "sufficiency_gate_calibrated": calibrated,
        "calibration_examples": {"answerable": len(calib_pos), "unanswerable": len(calib_neg)},
        "test_set": {"answerable": len(test_pos), "unanswerable": len(test_neg)},
        "partial_sample": (
            {"full_test_set_size": {"answerable": full_test_pos_size, "unanswerable": full_test_neg_size},
             "note": "Numbers below are from a SMALL SAMPLE, not the full test set -- "
                     "less statistically precise, not directly comparable to full-set results "
                     "from a different embedder/generator run."}
            if max_test_questions is not None else None
        ),
        "answer_guard": type(answer_guard).__name__ if answer_guard is not None else None,
        "answerability": type(answerability).__name__ if answerability is not None else None,
        "abstain_reasons_on_answerable": reasons_pos,
        "abstain_reasons_on_unanswerable": reasons_neg,
        "wrong_answers_among_attempted": attempted - keyword_hits,
        "attempted": attempted,
        "wrongly_abstained": wrongly_abstained,
        "coverage_rate": round(attempted / len(test_pos), 3) if test_pos else None,
        "keyword_hit_rate_on_attempted": round(keyword_hits / attempted, 3) if attempted else 0.0,
        "avg_grounding_score_on_attempted": round(statistics.mean(grounding_scores), 3) if grounding_scores else 0.0,
        "correctly_abstained_on_unanswerable": correctly_abstained,
        "hallucination_guard_rate": round(correctly_abstained / len(test_neg), 3) if test_neg else None,
        "latency_p50_ms": round(statistics.median(latencies) * 1000, 1) if latencies else None,
        "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95) - 1] * 1000, 1) if latencies else None,
    }

    if verbose:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real-embeddings", action="store_true",
        help="Use SentenceTransformerEmbedder instead of the default HashingEmbedder "
             "(needs `pip install sentence-transformers` + internet for the model download)",
    )
    parser.add_argument(
        "--real-llm", choices=["anthropic", "gemini"], default=None,
        help="Use a real LLM API call instead of the default extractive generator. "
             "'anthropic': needs `pip install anthropic` + ANTHROPIC_API_KEY (no ongoing "
             "free tier, small starter credit only). 'gemini': needs `pip install "
             "google-genai` + GEMINI_API_KEY (genuine free tier, no card required -- "
             "see llm_providers.py). Either makes one real API call per query.",
    )
    parser.add_argument(
        "--llm-model", default=None,
        help="Model ID for --real-llm (e.g. gemini-3.8-flash). Defaults to the provider's "
             "default in llm_providers.py. Note the API may alias a retired ID to a "
             "newer model; hallucination_eval.py records the model actually served.",
    )
    parser.add_argument(
        "--max-test-questions", type=int, default=None,
        help="Cap test questions per class (answerable/unanswerable) -- e.g. 8 means "
             "at most 8+8=16 total LLM calls, not the full ~150. For when a real daily "
             "API quota (e.g. a free-tier Gemini limit) makes the full test set "
             "infeasible in one day. Only affects --real-llm runs in practice -- "
             "the default extractive generator has no API cost to limit.",
    )
    parser.add_argument(
        "--elasticsearch", action="store_true",
        help="Use ElasticsearchLexicalIndex instead of the default rank_bm25-based "
             "LexicalIndex (needs `pip install elasticsearch` + a running Elasticsearch "
             "instance -- see README 'Swapping in Elasticsearch'). Checks whether the "
             "swap changes any eval numbers (it shouldn't -- BM25-family scoring "
             "either way).",
    )
    parser.add_argument("--guard", action="store_true", help="Also abstain when the learned Verity-Guard model flags the generated answer as unsupported.")
    parser.add_argument("--answerability", action="store_true", help="Also abstain when the learned answerability model says the evidence cannot answer the question.")
    parser.add_argument("--answerability-threshold", type=float, default=None, help="Override the answerability threshold (higher = fewer refusals).")
    args = parser.parse_args()

    chosen_embedder = None
    if args.real_embeddings:
        from .embedding import SentenceTransformerEmbedder
        chosen_embedder = SentenceTransformerEmbedder()

    chosen_lexical_index = None
    if args.elasticsearch:
        from .elasticsearch_index import ElasticsearchLexicalIndex
        chosen_lexical_index = ElasticsearchLexicalIndex()

    chosen_generator = None
    chosen_model = None
    if args.real_llm == "anthropic":
        from functools import partial

        from .generation import LLMGenerator
        from .llm_providers import DEFAULT_ANTHROPIC_MODEL, anthropic_complete_fn
        chosen_model = args.llm_model or DEFAULT_ANTHROPIC_MODEL
        chosen_generator = LLMGenerator(complete_fn=partial(anthropic_complete_fn, model=chosen_model))
    elif args.real_llm == "gemini":
        from functools import partial

        from .generation import LLMGenerator
        from .llm_providers import DEFAULT_GEMINI_MODEL, gemini_complete_fn
        chosen_model = args.llm_model or DEFAULT_GEMINI_MODEL
        chosen_generator = LLMGenerator(complete_fn=partial(gemini_complete_fn, model=chosen_model))
    elif args.llm_model:
        parser.error("--llm-model needs --real-llm (the default extractive generator has no model)")

    chosen_guard = None
    if args.guard:
        from .guard import LearnedGuard
        chosen_guard = LearnedGuard()

    chosen_answerability = None
    if args.answerability:
        from .guard import AnswerabilityGate
        chosen_answerability = AnswerabilityGate(threshold=args.answerability_threshold)

    run_eval(answerability=chosen_answerability, answer_guard=chosen_guard, embedder=chosen_embedder,
             generator=chosen_generator, lexical_index=chosen_lexical_index,
             max_test_questions=args.max_test_questions, llm_model=chosen_model)
