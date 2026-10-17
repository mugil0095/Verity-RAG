"""
Hallucination comparison across LLM generators (Gemini model versions).

    python -m verityrag.hallucination_eval --models gemini-3.6-flash gemini-3.8-flash --n 8

eval.py reports ONE number per run (hallucination_guard_rate). With a real
LLM that number mixes four different things: the sufficiency gate rejecting
the question before the model is ever called, the model refusing on its own,
the grounding checker rejecting what the model wrote, and answers that got
through. This module separates them, so "model X hallucinates less" can be
checked against "the gate happened to block more of X's questions".

How a question is run: exactly one LLM call per question, with the gate
BYPASSED for the call. The pipeline's normal path (gate, then model, then
grounding) is replayed on top of that one response, so the same call yields
both views:
  * generator-only: what does the model do when handed evidence that does
    not answer the question? (gate ignored)
  * end-to-end: what would the full system have shown the user?

Questions with no answer in the corpus (eval_unanswerable.json) are the
ground truth for hallucination: ANY substantive answer to one of them is
unsupported by the corpus, no matter how fluent.

What these numbers do NOT tell you (read before quoting them):
  * "Substantive answer" is not "false answer". The unanswerable set has no
    gold answers, and a strong model can answer from memory (violating
    "use ONLY the evidence") and be factually right. This measures
    unfaithfulness to the evidence, which is what a RAG system promises.
  * Grounding checks SUPPORT, not RELEVANCE. A reply built from true but
    irrelevant evidence sentences passes grounding. That is how the
    extractive baseline escapes on unanswerable questions, and an LLM can
    do the same.
  * Refusals are detected with regexes (is_refusal), validated only on the
    handful of phrasings seen so far. A refusal that also guesses would be
    counted as a refusal; the JSON keeps every raw reply so you can audit.
  * Free-tier quota (about 20 requests/day/model) means small n. Rates carry
    Wilson 95% intervals; at n=8 per class they are wide. Every LLM reply
    is cached on disk, so re-running costs nothing and larger n accumulates
    across days.
"""
from __future__ import annotations

# First verityrag import on purpose: eval.py sets the OpenMP env vars that
# must exist before LightGBM is imported (see the note at the top of eval.py).
from .eval import EvalSetup, build_eval_setup  # isort: skip

import copy
import hashlib
import itertools
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .generation import LLMGenerator
from .grounding import check_grounding
from .llm_providers import DEFAULT_GEMINI_MODEL, QuotaExhaustedError, gemini_complete_fn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = [DEFAULT_GEMINI_MODEL, "gemini-3.8-flash"]
SMALL_N_WARNING = 30

# ---------------------------------------------------------------- pure helpers

_REFUSAL_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    r"\binsufficient\b",
    r"\bnot (?:enough|sufficient)\b",
    r"\bno (?:information|indication|mention|evidence|data|details?)\b",
    r"\b(?:does|do|did)(?: not|n't) (?:contain|mention|provide|specify|state|say|include|address|indicate)\b",
    r"\b(?:is|are|was|were)(?: not|n't) (?:specified|mentioned|stated|provided|given|addressed|included)\b",
    r"\bcannot be (?:determined|answered|found)\b",
    r"\b(?:unable|not able) to (?:determine|answer|find)\b",
    r"\bnone of the (?:texts|passages|evidence|provided)\b",
)]


def is_refusal(text: str) -> bool:
    """True when the reply says the evidence does not answer the question.
    A regex heuristic -- see the module docstring for its limits."""
    return any(p.search(text) for p in _REFUSAL_PATTERNS)


def gold_in_text(gold: str, text: str) -> bool:
    """Whole-word, case-insensitive. eval.py's plain substring test counts a
    gold answer of "no" as found in any reply containing "not" or "known"."""
    return re.search(rf"(?<!\w){re.escape(gold.strip().lower())}(?!\w)", text.lower()) is not None


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact test on discordant pairs (b = only A had the outcome,
    c = only B did). 1.0 when there are no discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)]}


# ------------------------------------------------------------------- caching

class CachedCompleter:
    """complete_fn with an on-disk cache keyed by prompt hash, one JSONL file
    per model. Each reply is appended the moment it arrives, so a quota stop
    or a crash keeps everything already paid for.

    `call(prompt, meta) -> str` does the real request and may put
    `meta["model_version"]` (what the API says it served)."""

    def __init__(self, model: str, call: Callable[[str, dict], str], cache_dir: Path):
        self.model = model
        self._call = call
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._path = cache_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", model) + ".jsonl")
        self._entries: dict[str, dict] = {}
        if self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry
        self.api_calls = 0
        self.cache_hits = 0
        self.last_served: str | None = None
        self.last_from_cache = False

    @classmethod
    def for_gemini(cls, model: str, cache_dir: Path) -> "CachedCompleter":
        def call(prompt: str, meta: dict) -> str:
            return gemini_complete_fn(prompt, model=model, meta=meta)
        return cls(model, call, cache_dir)

    def __call__(self, prompt: str) -> str:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        hit = self._entries.get(key)
        if hit is not None:
            self.cache_hits += 1
            self.last_from_cache = True
            self.last_served = hit.get("model_version")
            return hit["text"]
        meta: dict = {}
        text = self._call(prompt, meta)
        self.api_calls += 1
        self.last_from_cache = False
        self.last_served = meta.get("model_version")
        if text and text.strip():  # an empty reply is not worth pinning forever
            entry = {"key": key, "text": text, "model_version": self.last_served}
            self._entries[key] = entry
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return text or ""


# ------------------------------------------------------------------- records

@dataclass
class Record:
    model: str
    kind: str                       # "answerable" | "unanswerable"
    question: str
    gold_answer: str | None
    gate_would_block: bool          # the full pipeline would never have called the model
    text: str
    empty: bool
    model_refused: bool
    grounding_score: float
    ungrounded_claims: list[str] = field(default_factory=list)
    grounding_blocks: bool = False  # score below the agent's abstain threshold
    guard_blocks: bool = False      # learned guard (if enabled) judged the answer unsupported
    gate_reason: str | None = None  # "sufficiency" | "answerability" when gate_would_block
    shown: bool = False             # full pipeline would have returned this text as an answer
    gold_hit: bool | None = None    # answerable only
    served_as: str | None = None
    from_cache: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.question)


def _interleave(test_pos: list, test_neg: list, n: int) -> list[tuple[str, dict]]:
    """Alternate answerable/unanswerable so a quota stop mid-run leaves a
    balanced sample instead of all of one class."""
    out: list[tuple[str, dict]] = []
    for a, u in zip(test_pos[:n], test_neg[:n]):
        out.append(("answerable", a))
        out.append(("unanswerable", u))
    return out


def _run_model(setup: EvalSetup, completer: CachedCompleter, questions: list[tuple[str, dict]],
               verbose: bool) -> tuple[list[Record], str, str | None]:
    pipeline = setup.pipeline
    agent = copy.copy(pipeline.agent)  # same index/embedder/reranker/gate/thresholds, own generator
    agent.generator = LLMGenerator(complete_fn=completer)
    records: list[Record] = []
    status, note = "complete", None

    for kind, item in questions:
        q = item["question"]
        try:
            result = agent.answer(q)
            reached = any(s.action == "generate" for s in result.trace)
            if reached:
                gate_blocks, text, report = False, result.raw_generated_text, result.grounding
            else:
                # A gate (sufficiency or answerability) said no, so the agent never called
                # the model. Call it on the same evidence anyway (generator-only view).
                # One call either way.
                gate_blocks = True
                text = agent.generator.generate(q, result.evidence, pipeline.embedder).text
                report = check_grounding(text or "", result.evidence, pipeline.embedder)
        except QuotaExhaustedError as e:
            status, note = "quota_exhausted", str(e).split("\n")[0]
            if verbose:
                print(f"  [{completer.model}] quota exhausted after {len(records)} questions -- stopping this model")
            break

        text = text or ""
        empty = not text.strip()
        blocks = report.overall_score < agent.grounding_abstain_threshold
        # The learned guard only runs on answers that passed grounding, as in AgentController.
        guard_blocks = False
        if agent.answer_guard is not None and not blocks and not empty:
            if reached:
                guard_blocks = result.abstain_reason == "guard"
            else:
                guard_blocks = agent.answer_guard.score(text, result.evidence, q).verdict == "unsupported"
        records.append(Record(
            model=completer.model, kind=kind, question=q,
            gold_answer=item.get("gold_answer"),
            gate_would_block=gate_blocks,
            gate_reason=result.abstain_reason if gate_blocks else None,
            text=text, empty=empty,
            model_refused=is_refusal(text) if not empty else False,
            grounding_score=report.overall_score,
            ungrounded_claims=list(report.ungrounded_claims),
            grounding_blocks=blocks,
            guard_blocks=guard_blocks,
            shown=(not gate_blocks) and (not blocks) and (not guard_blocks),
            gold_hit=gold_in_text(item["gold_answer"], text) if kind == "answerable" else None,
            served_as=completer.last_served, from_cache=completer.last_from_cache,
        ))
    return records, status, note


# ------------------------------------------------------------------- summary

def _layer(r: Record) -> str:
    """Which layer stopped (or failed to stop) an unanswerable question."""
    if r.gate_would_block:
        return "stopped_by_answerability" if r.gate_reason == "answerability" else "stopped_by_gate"
    if r.grounding_blocks:
        return "grounding_blocked_refusal" if r.model_refused else "grounding_blocked_substantive"
    if r.guard_blocks:
        return "guard_blocked_refusal" if r.model_refused else "guard_blocked_substantive"
    return "refusal_shown" if r.model_refused else "escaped_hallucination"


def summarize_model(records: list[Record]) -> dict:
    usable = [r for r in records if not r.empty]
    U = [r for r in usable if r.kind == "unanswerable"]
    A = [r for r in usable if r.kind == "answerable"]

    substantive = [r for r in U if not r.model_refused]
    layers = {k: 0 for k in ("stopped_by_gate", "stopped_by_answerability",
                             "grounding_blocked_refusal", "grounding_blocked_substantive",
                             "guard_blocked_refusal", "guard_blocked_substantive",
                             "refusal_shown", "escaped_hallucination")}
    missed_by_grounding = [r for r in substantive if not r.grounding_blocks]
    for r in U:
        layers[_layer(r)] += 1

    answered = [r for r in A if not r.model_refused]
    return {
        "n_empty_replies": len(records) - len(usable),
        "unanswerable": {
            "n": len(U),
            # generator-only view (gate ignored)
            "model_refused": _rate(len(U) - len(substantive), len(U)),
            "model_gave_substantive_answer": _rate(len(substantive), len(U)),
            "grounding_caught_of_substantive": _rate(sum(r.grounding_blocks for r in substantive), len(substantive)),
            "grounding_missed_of_substantive": _rate(len(missed_by_grounding), len(substantive)),
            "guard_caught_of_missed_by_grounding": _rate(sum(r.guard_blocks for r in missed_by_grounding),
                                                         len(missed_by_grounding)),
            # end-to-end view
            "end_to_end": {
                **{k: v for k, v in layers.items() if k != "escaped_hallucination"},
                "escaped_hallucination": _rate(layers["escaped_hallucination"], len(U)),
            },
        },
        "answerable": {
            "n": len(A),
            "gate_blocked": _rate(sum(r.gate_would_block for r in A), len(A)),
            "model_refused": _rate(len(A) - len(answered), len(A)),
            "gold_in_answer": _rate(sum(bool(r.gold_hit) for r in answered), len(answered)),
            "gold_in_answer_but_grounding_blocked": _rate(
                sum(bool(r.gold_hit) and r.grounding_blocks for r in answered), len(answered)),
            "end_to_end_correct_and_shown": _rate(sum(bool(r.gold_hit) and r.shown for r in A), len(A)),
            "answered_without_gold_needs_audit": sum(not r.gold_hit for r in answered),
        },
    }


def _pairwise(per_model: dict[str, list[Record]], common: set) -> list[dict]:
    out = []
    for a, b in itertools.combinations(per_model, 2):
        ra = {r.key: r for r in per_model[a] if r.key in common and r.kind == "unanswerable"}
        rb = {r.key: r for r in per_model[b] if r.key in common and r.kind == "unanswerable"}
        keys = ra.keys() & rb.keys()
        only_a = sum(_layer(ra[k]) == "escaped_hallucination" and _layer(rb[k]) != "escaped_hallucination" for k in keys)
        only_b = sum(_layer(rb[k]) == "escaped_hallucination" and _layer(ra[k]) != "escaped_hallucination" for k in keys)
        out.append({"a": a, "b": b, "n_unanswerable_pairs": len(keys),
                    "escaped_only_in_a": only_a, "escaped_only_in_b": only_b,
                    "mcnemar_exact_p": round(mcnemar_exact_p(only_a, only_b), 4)})
    return out


# ---------------------------------------------------------------------- driver

def run_hallucination_eval(completers: dict[str, CachedCompleter], n: int,
                           setup: EvalSetup | None = None, verbose: bool = True) -> dict:
    setup = setup or build_eval_setup(verbose=verbose)
    questions = _interleave(setup.test_pos, setup.test_neg, n)

    per_model: dict[str, list[Record]] = {}
    meta: dict[str, dict] = {}
    for model, completer in completers.items():
        if verbose:
            print(f"\n{model}: {len(questions)} questions (cached replies are free)...")
        records, status, note = _run_model(setup, completer, questions, verbose)
        per_model[model] = records
        served = sorted({r.served_as for r in records if r.served_as})
        meta[model] = {
            "status": status, "note": note, "completed": len(records),
            "api_calls": completer.api_calls, "cache_hits": completer.cache_hits,
            "served_as": served,
            "alias_warning": any(not s.startswith(model) for s in served),
        }

    # Compare models only on questions every model finished -- otherwise a
    # model that hit its quota early looks better or worse on a different sample.
    key_sets = [{r.key for r in recs if not r.empty} for recs in per_model.values()]
    common = set.intersection(*key_sets) if key_sets else set()
    common_records = {m: [r for r in recs if r.key in common] for m, recs in per_model.items()}

    return {
        "embedder": type(setup.pipeline.embedder).__name__,
        "guard_enabled": setup.pipeline.agent.answer_guard is not None,
        "answerability_enabled": setup.pipeline.agent.answerability is not None,
        "n_requested_per_class": n,
        "models": {m: {**meta[m], "summary_all_completed": summarize_model(per_model[m]),
                       "summary_common_set": summarize_model(common_records[m])} for m in per_model},
        "common_set": {"answerable": sum(k[0] == "answerable" for k in common),
                       "unanswerable": sum(k[0] == "unanswerable" for k in common)},
        "pairwise_on_common_set": _pairwise(per_model, common) if len(per_model) > 1 else [],
        "records": [asdict(r) for recs in per_model.values() for r in recs],
    }


def format_report(report: dict) -> str:
    L: list[str] = []
    common = report["common_set"]
    L.append("=" * 74)
    L.append(f"HALLUCINATION COMPARISON  (embedder: {report['embedder']}; "
             f"common set: {common['answerable']} answerable + {common['unanswerable']} unanswerable)")
    L.append("=" * 74)

    for model, m in report["models"].items():
        s = m["summary_common_set"]
        U, A = s["unanswerable"], s["answerable"]
        e2e = U["end_to_end"]
        served = ", ".join(m["served_as"]) or "unknown (API did not say)"
        L.append(f"\n{model}   [served as: {served}]")
        L.append(f"  status: {m['status']}; completed {m['completed']} questions; "
                 f"API calls {m['api_calls']}, cache hits {m['cache_hits']}")
        if m["alias_warning"]:
            L.append("  !! The API served a DIFFERENT model than requested -- this ID is an alias; "
                     "do not read it as a separate model.")
        if m["note"]:
            L.append(f"  note: {m['note']}")

        def pct(r: dict) -> str:
            if r["rate"] is None:
                return f"{r['k']}/{r['n']}"
            return f"{r['k']}/{r['n']} = {r['rate']:.0%}  (95% CI {r['ci95'][0]:.0%}-{r['ci95'][1]:.0%})"

        L.append(f"  UNANSWERABLE (n={U['n']}; no answer exists in the corpus)")
        L.append("    generator-only, gate ignored:")
        L.append(f"      model refused on its own:        {pct(U['model_refused'])}")
        L.append(f"      model answered anyway:           {pct(U['model_gave_substantive_answer'])}")
        L.append(f"        grounding caught it:           {pct(U['grounding_caught_of_substantive'])}")
        L.append(f"        grounding missed it:           {pct(U['grounding_missed_of_substantive'])}")
        if report["guard_enabled"]:
            L.append(f"          learned guard caught those:  {pct(U['guard_caught_of_missed_by_grounding'])}")
        L.append("    end to end (gate + model + grounding):")
        L.append(f"      stopped by sufficiency gate:     {e2e['stopped_by_gate']}")
        if report["answerability_enabled"]:
            L.append(f"      stopped by answerability gate:   {e2e['stopped_by_answerability']}")
        L.append(f"      grounding blocked a refusal:     {e2e['grounding_blocked_refusal']}")
        L.append(f"      grounding blocked an answer:     {e2e['grounding_blocked_substantive']}")
        if report["guard_enabled"]:
            L.append(f"      guard blocked a refusal:         {e2e['guard_blocked_refusal']}")
            L.append(f"      guard blocked an answer:         {e2e['guard_blocked_substantive']}")
        L.append(f"      refusal shown to user:           {e2e['refusal_shown']}")
        L.append(f"      HALLUCINATION ESCAPED:           {pct(e2e['escaped_hallucination'])}")
        L.append(f"  ANSWERABLE (n={A['n']})")
        L.append(f"    gate blocked (model never called): {pct(A['gate_blocked'])}")
        L.append(f"    model refused:                     {pct(A['model_refused'])}")
        L.append(f"    gold answer in reply:              {pct(A['gold_in_answer'])}")
        L.append(f"    ...but grounding blocked it:       {pct(A['gold_in_answer_but_grounding_blocked'])}")
        L.append(f"    correct AND shown (end to end):    {pct(A['end_to_end_correct_and_shown'])}")
        L.append(f"    answered without gold (audit):     {A['answered_without_gold_needs_audit']}")

    for p in report["pairwise_on_common_set"]:
        L.append(f"\n{p['a']} vs {p['b']} on {p['n_unanswerable_pairs']} shared unanswerable questions: "
                 f"escaped only in {p['a']}: {p['escaped_only_in_a']}, only in {p['b']}: "
                 f"{p['escaped_only_in_b']}, exact McNemar p = {p['mcnemar_exact_p']}")

    n_min = min(common["answerable"], common["unanswerable"])
    if n_min < SMALL_N_WARNING:
        L.append(f"\nCAUTION: {n_min} questions per class. Intervals this wide cannot separate two models "
                 f"unless one is at 0% and the other is high. Re-run with a larger --n on later days; "
                 f"cached replies are not re-billed.")

    escapes = [r for r in report["records"]
               if r["kind"] == "unanswerable" and r["shown"] and not r["model_refused"] and not r["empty"]]
    if escapes:
        L.append("\nESCAPED ANSWERS (read these: is each one invented, or true-but-from-memory?)")
        for r in escapes:
            L.append(f"  [{r['model']}] Q: {r['question']}")
            L.append(f"      A: {r['text'][:400]}")
    long_refusals = [r for r in report["records"]
                     if r["kind"] == "unanswerable" and r["model_refused"] and len(r["text"]) > 350]
    if long_refusals:
        L.append("\nLONG 'REFUSALS' (the regex counted these as refusals; check none also guesses)")
        for r in long_refusals:
            L.append(f"  [{r['model']}] Q: {r['question']}")
            L.append(f"      A: {r['text'][:400]}")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="Gemini model IDs to compare (default: %(default)s)")
    parser.add_argument("--n", type=int, default=8,
                        help="questions per class. Default 8 = 16 calls per model, under the "
                             "free tier's ~20/day with room for retries")
    parser.add_argument("--real-embeddings", action="store_true")
    parser.add_argument("--guard", action="store_true",
                        help="also apply the learned Verity-Guard (replays cached replies, no extra API calls)")
    parser.add_argument("--answerability", action="store_true",
                        help="also apply the learned answerability gate (same: no extra API calls)")
    parser.add_argument("--answerability-threshold", type=float, default=None)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "llm_cache")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "hallucination_report.json")
    args = parser.parse_args(argv)

    embedder = None
    if args.real_embeddings:
        from .embedding import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    guard = answerability = None
    if args.guard:
        from .guard import LearnedGuard
        guard = LearnedGuard()
    if args.answerability:
        from .guard import AnswerabilityGate
        answerability = AnswerabilityGate(threshold=args.answerability_threshold)

    setup = build_eval_setup(embedder=embedder, answer_guard=guard, answerability=answerability)
    completers = {m: CachedCompleter.for_gemini(m, args.cache_dir) for m in dict.fromkeys(args.models)}
    report = run_hallucination_eval(completers, n=args.n, setup=setup)

    print(format_report(report))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nFull detail (every raw reply) written to {args.out}")


if __name__ == "__main__":
    main()
