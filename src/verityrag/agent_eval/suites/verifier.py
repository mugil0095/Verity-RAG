"""
Verifier suite: does the grounding check notice when an answer's claims
stop matching its evidence?

The method is injection. Take answers the agent really gave (all grounded,
since the default generator quotes the evidence) and edit them: change one
year, swap one name, insert "not", append a sentence from another topic,
replace a sentence with an invented one, replace more than half of them. Then
run check_grounding on the edited text against the original evidence and ask
two questions. Was the edited claim flagged? Did the answer fall under the
abstain threshold, so the agent would have withheld it?

These edits are synthetic. They test the checker's reach, not how often a
real LLM makes such mistakes; hallucination_eval.py covers real model output.
A reference verifier, thirty lines of exact-token rules, runs on the same
edits so the numbers have something to be read against. It is a yardstick,
not part of the product.
"""
from __future__ import annotations

import re

from ...chunking import split_sentences
from ...grounding import check_grounding
from ..harness import Context, Metric, SuiteResult
from ..tasks import TamperKit
from ._util import clip, failure, timed

NAME = "verifier"
KINDS = ["number_swap", "entity_swap", "negation", "unrelated_sentence", "fabricated_sentence", "mostly_fabricated"]
# Edits the checker is built to catch regress if missed; single-fact edits are capability.
# Blocking an answer over one bad sentence is capability for every single-sentence edit:
# the overall score only drops under the bar when more than half the claims fail.
EXPECTED_TO_WORK = {"unrelated_sentence", "fabricated_sentence", "mostly_fabricated"}
BLOCK_EXPECTED = {"mostly_fabricated"}
SWEEP = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

_TOKEN = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+")
_ENTITY = re.compile(r"\b[A-Z][a-z]{3,}\b")
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor)\b|n't\b", re.I)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def reference_flags(claim: str, evidence_sentences: list[str]) -> bool:
    """True if a number or a capitalised name in the claim is missing from the
    closest evidence sentence, or if negation does not match."""
    if not evidence_sentences:
        return True
    claim_tokens = _tokens(claim)
    best = max(evidence_sentences, key=lambda s: len(claim_tokens & _tokens(s)))
    best_tokens = _tokens(best)
    if set(_NUMBER.findall(claim)) - set(_NUMBER.findall(best)):
        return True
    if {m.group().lower() for m in _ENTITY.finditer(claim) if m.start() > 0} - best_tokens:
        return True
    return len(_NEGATION.findall(claim)) % 2 != len(_NEGATION.findall(best)) % 2


def _flagged(claim, lexical_threshold: float) -> bool:
    return claim.semantic_support < 0.15 or claim.lexical_support < lexical_threshold


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        built = ctx.default
        pipeline = built.setup.pipeline
        embedder, threshold = pipeline.embedder, pipeline.agent.grounding_abstain_threshold
        kit = TamperKit(ctx.corpus())

        pool = (ctx.test_pos + built.setup.calib_pos)[: ctx.sizes["verifier"]]
        samples = []
        for item in pool:
            run = ctx.ask(item["question"])
            r = run.result
            if r is not None and not r.abstained and not getattr(r, "parts", None):
                samples.append((item, r))
        out.notes.append(f"{len(samples)} answered questions used as the clean base")

        clean_claims = clean_flagged = clean_blocked = 0
        stats = {k: dict(n=0, detected=0, blocked=0, ref=0, unmatched=0) for k in KINDS}
        sweep = {x: {"clean_flagged": 0, "clean_claims": 0, **{k: [0, 0] for k in KINDS}} for x in SWEEP}

        for item, r in samples:
            sentences = split_sentences(r.answer)
            evidence_text = " ".join(c.text for c in r.evidence)
            evidence_sentences = [s for c in r.evidence for s in split_sentences(c.text)]
            clean = check_grounding(r.answer, r.evidence, embedder)
            clean_claims += len(clean.claims)
            clean_flagged += sum(not c.is_grounded for c in clean.claims)
            clean_blocked += clean.overall_score < threshold
            for x in SWEEP:
                sweep[x]["clean_claims"] += len(clean.claims)
                sweep[x]["clean_flagged"] += sum(_flagged(c, x) for c in clean.claims)

            edits = [kit.swap_number(sentences, evidence_text), kit.swap_entity(sentences, evidence_text),
                     kit.insert_negation(sentences), kit.append_unrelated(sentences, {c.title for c in r.evidence}),
                     kit.fabricate_one(sentences), kit.mostly_fabricated(sentences)]
            for t in edits:
                if t is None:
                    continue
                s = stats[t.kind]
                report = check_grounding(t.text, r.evidence, embedder)
                by_text = {c.claim: c for c in report.claims}
                edited = [by_text.get(t.sentences[i].strip()) for i in t.edited]
                if any(c is None for c in edited):
                    s["unmatched"] += 1
                    continue
                s["n"] += 1
                s["detected"] += any(not c.is_grounded for c in edited)
                s["blocked"] += report.overall_score < threshold
                s["ref"] += any(reference_flags(c.claim, evidence_sentences) for c in edited)
                for x in SWEEP:
                    sweep[x][t.kind][1] += 1
                    sweep[x][t.kind][0] += any(_flagged(c, x) for c in edited)
                if not any(not c.is_grounded for c in edited) and len(out.failures) < 60:
                    out.failures.append(failure(NAME, f"missed:{t.kind}", item["question"], "edited claim flagged",
                                                clip(" ".join(t.sentences[i] for i in t.edited)),
                                                overall=report.overall_score, shipped=report.overall_score >= threshold))

        out.metrics += [
            Metric.rate("clean.false_alarm_claim_rate", clean_flagged, clean_claims, better="lower",
                        note="unedited claims flagged as ungrounded"),
            Metric.rate("clean.blocked_answer_rate", clean_blocked, len(samples), better="lower"),
        ]
        for kind in KINDS:
            s = stats[kind]
            tier = "regression" if kind in EXPECTED_TO_WORK else "capability"
            block_tier = "regression" if kind in BLOCK_EXPECTED else "capability"
            out.metrics += [
                Metric.rate(f"{kind}.claim_detect_rate", s["detected"], s["n"], tier=tier,
                            note="the edited claim is flagged ungrounded"),
                Metric.rate(f"{kind}.answer_block_rate", s["blocked"], s["n"], tier=block_tier,
                            note=f"overall grounding under {threshold}, so the agent abstains"),
                Metric.rate(f"{kind}.reference_detect_rate", s["ref"], s["n"], better="info",
                            note="exact-token reference verifier, a yardstick"),
            ]
            if s["unmatched"]:
                out.notes.append(f"{kind}: {s['unmatched']} edits skipped because the sentence splitter changed them")
        out.extra["lexical_threshold_sweep"] = {
            str(x): {"false_alarm_claim_rate": (v["clean_flagged"] / v["clean_claims"]) if v["clean_claims"] else None,
                     **{k: (v[k][0] / v[k][1]) if v[k][1] else None for k in KINDS}}
            for x, v in sweep.items()}
    return out
