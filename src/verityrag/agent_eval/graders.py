"""
Code-based graders. Each takes what the agent returned and gives a plain
verdict, with no model call, so a run is free, repeatable and checkable by
reading the code.

Two kinds live here. Outcome graders ask whether the answer is right (gold
text present, abstained when it should). Trace graders ask whether the agent
kept its own rules: the step sequence is legal, nothing was generated without
evidence, a shipped answer cleared the grounding bar. Trace graders check
invariants only. They never say which path the agent should have taken, so
a better strategy is not marked wrong for being different.
"""
from __future__ import annotations

import re
import string

NOT_ANSWERED = " Not answered (insufficient evidence):"
ABSTAIN_REASONS = {"sufficiency", "answerability", "grounding", "guard"}

_PUNCT = set(string.punctuation)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")


def normalize(text: str | None) -> str:
    """SQuAD-style answer normalisation: lower case, no punctuation, no articles."""
    text = "".join(ch for ch in (text or "").lower() if ch not in _PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def contains_gold(gold: str, text: str | None) -> bool:
    gold_n = normalize(gold)
    return bool(gold_n) and gold_n in normalize(text)


def contains_gold_raw(gold: str, text: str | None) -> bool:
    """The rule eval.py and compound_eval.py use, kept so numbers line up with the README."""
    return gold.lower() in (text or "").lower()


def answer_body(answer: str | None) -> str:
    """The answer without the multi-agent 'Not answered' disclaimer."""
    return (answer or "").split(NOT_ANSWERED)[0]


INVARIANTS = [
    "trace_grammar", "terminal_step_matches_outcome", "answer_iff_not_abstained", "abstain_reason_valid",
    "hops_used_equals_trace_length", "hop_budget", "one_generation_per_part", "no_generation_without_evidence",
    "evidence_ids_exist", "answer_cleared_grounding_bar", "grounding_abstain_below_bar",
    "disclaimer_lists_abstained_parts", "extractive_answer_is_verbatim_evidence",
]

# --- trace grammar ----------------------------------------------------------

_LETTER = {"plan": "P", "retrieve": "R", "reformulate": "F", "generate": "G",
           "merge": "M", "answer": "A", "abstain": "B"}
_SINGLE = re.compile(r"^R(?:FR)*G?[AB]$")
_MULTI = re.compile(r"^P(?:R(?:FR)*G?[AB])+M?[AB]$")


def trace_shape(trace) -> str:
    return "".join(_LETTER.get(step.action, "?") for step in trace)


def check_result(result, *, index_ids: set[str], max_hops: int, threshold: float,
                 generator_name: str = "extractive", evidence_sentences: list[str] | None = None) -> list[str]:
    """Names of the invariants this result breaks. An empty list is a pass."""
    broken: list[str] = []
    trace = list(result.trace)
    shape = trace_shape(trace)
    parts = list(getattr(result, "parts", []) or [])
    multi = shape.startswith("P")
    n_parts = len(parts) if multi else 1

    if not (_MULTI if multi else _SINGLE).match(shape):
        broken.append("trace_grammar")
    last = trace[-1].action if trace else None
    if last != ("abstain" if result.abstained else "answer"):
        broken.append("terminal_step_matches_outcome")
    if (result.answer is None) != result.abstained:
        broken.append("answer_iff_not_abstained")
    reason_ok = (result.abstain_reason is None) if not result.abstained else (result.abstain_reason in ABSTAIN_REASONS)
    if not reason_ok:
        broken.append("abstain_reason_valid")
    if result.hops_used != len(trace):
        broken.append("hops_used_equals_trace_length")

    if shape.count("R") > (max_hops + 1) * n_parts or shape.count("F") > max_hops * n_parts:
        broken.append("hop_budget")
    if shape.count("G") > n_parts:
        broken.append("one_generation_per_part")

    # Cost safety: a question the gate refused must never reach the generator.
    # Matters most with a paid LLM generator, where each generate step is a billed call.
    if multi:
        no_evidence = [p for p in parts if p.abstain_reason in ("sufficiency", "answerability")]
        if any("generate" in {s.action for s in (p.retriever_steps + p.verifier_steps)} for p in no_evidence):
            broken.append("no_generation_without_evidence")
    elif result.abstain_reason in ("sufficiency", "answerability") and "G" in shape:
        broken.append("no_generation_without_evidence")

    if any(c.chunk_id not in index_ids for c in result.evidence):
        broken.append("evidence_ids_exist")

    if not result.abstained:
        report = result.grounding
        if report is None or report.overall_score < threshold or not result.evidence:
            broken.append("answer_cleared_grounding_bar")
    elif result.abstain_reason == "grounding" and result.grounding is not None \
            and result.grounding.overall_score >= threshold:
        broken.append("grounding_abstain_below_bar")

    if multi and not result.abstained:
        skipped = [p.sub_question for p in parts if p.abstained]
        said = NOT_ANSWERED in (result.answer or "")
        tail = (result.answer or "").split(NOT_ANSWERED)[-1] if said else ""
        if said != bool(skipped) or any(q not in tail for q in skipped):
            broken.append("disclaimer_lists_abstained_parts")

    if generator_name == "extractive" and evidence_sentences is not None and not result.abstained:
        if not covered_by(answer_body(result.answer), evidence_sentences):
            broken.append("extractive_answer_is_verbatim_evidence")
    return broken


def covered_by(text: str, sentences: list[str]) -> bool:
    """True if `text` is a run of the given sentences joined by single spaces,
    which is what the extractive generator emits. `sentences` is sorted
    longest first so a long sentence is never read as its own prefix."""
    rest = text.strip()
    while rest:
        for sentence in sentences:
            if rest.startswith(sentence) and (len(rest) == len(sentence) or rest[len(sentence)] == " "):
                rest = rest[len(sentence):].lstrip()
                break
        else:
            return False
    return True


def signature(result) -> tuple:
    """What 'the same answer' means when checking that two runs agree."""
    return (result.answer, result.abstained, result.abstain_reason,
            tuple(s.action for s in result.trace), tuple(c.chunk_id for c in result.evidence))
