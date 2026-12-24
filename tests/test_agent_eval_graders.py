"""The graders grade the agent, so they get graded too.

For every trace invariant there is one result built to break exactly that rule.
If a grader stopped firing, a clean run of the eval would look the same as a
broken agent, and nothing else in the suite would notice.
"""
import copy

import pytest

from verityrag.agent import AgentResult, AgentStep
from verityrag.agent_eval import graders
from verityrag.grounding import ClaimGrounding, GroundingReport
from verityrag.multi_agent import MultiAgentResult, PartResult
from verityrag.retrieval import RetrievedChunk

INDEX_IDS = {"c1", "c2"}
KW = dict(index_ids=INDEX_IDS, max_hops=2, threshold=0.5)
SENTENCE = "Warsaw is the capital of Poland."
SENTENCES = sorted([SENTENCE, "It lies on the Vistula."], key=len, reverse=True)


def step(action: str, hop: int = 0) -> AgentStep:
    return AgentStep(hop, "q", 0, 0.0, action)


def chunk(chunk_id: str = "c1") -> RetrievedChunk:
    return RetrievedChunk(chunk_id, "d1", "Warsaw", SENTENCE, 1.0, 0.5, 0.5)


def report(score: float) -> GroundingReport:
    return GroundingReport([ClaimGrounding("x", 0.5, 1.0, score >= 0.5, "c1")], score, [], "grounded")


def answered(**over) -> AgentResult:
    base = dict(query="q", answer=SENTENCE, grounding=report(1.0), evidence=[chunk()], hops_used=3,
                abstained=False, trace=[step("retrieve"), step("generate"), step("answer")], abstain_reason=None)
    base.update(over)
    return AgentResult(**base)


def abstained(reason: str = "sufficiency", **over) -> AgentResult:
    base = dict(query="q", answer=None, grounding=None, evidence=[], hops_used=2, abstained=True,
                trace=[step("retrieve"), step("abstain")], abstain_reason=reason)
    base.update(over)
    return AgentResult(**base)


def part(question: str, was_abstained: bool, reason: str | None = None, extra=()) -> PartResult:
    steps = [step("retrieve")] + [step(a) for a in extra]
    return PartResult(question, None if was_abstained else SENTENCE, was_abstained, reason,
                      None if was_abstained else 1.0, [] if was_abstained else ["c1"], steps[:1], steps[1:])


def multi(answer: str, parts: list[PartResult], trace_letters: list[str], **over) -> MultiAgentResult:
    names = {"P": "plan", "R": "retrieve", "F": "reformulate", "G": "generate", "M": "merge", "A": "answer", "B": "abstain"}
    trace = [step(names[c]) for c in trace_letters]
    base = dict(query="q", answer=answer, grounding=report(1.0), evidence=[chunk()], hops_used=len(trace),
                abstained=False, trace=trace, abstain_reason=None, plan=[p.sub_question for p in parts], parts=parts)
    base.update(over)
    return MultiAgentResult(**base)


def good_multi() -> MultiAgentResult:
    both = [part("One?", False, extra=["generate", "answer"]), part("Two?", False, extra=["generate", "answer"])]
    return multi(SENTENCE, both, list("PRGARGAMA"))


def good_multi_with_a_skipped_part() -> MultiAgentResult:
    parts = [part("One?", False, extra=["generate", "answer"]), part("Two?", True, "sufficiency", extra=["abstain"])]
    return multi(SENTENCE + graders.NOT_ANSWERED + " Two?", parts, list("PRGARBMA"))


# --- clean results pass ------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda: answered(),
    lambda: abstained("sufficiency"),
    lambda: abstained("answerability"),
    lambda: abstained("guard", trace=[step("retrieve"), step("generate"), step("abstain")], hops_used=3),
    lambda: abstained("grounding", grounding=report(0.2), hops_used=3,
                      trace=[step("retrieve"), step("generate"), step("abstain")]),
    lambda: answered(trace=[step(a) for a in ("retrieve", "reformulate", "retrieve", "generate", "answer")], hops_used=5),
    lambda: good_multi(),
    lambda: good_multi_with_a_skipped_part(),
])
def test_clean_results_break_nothing(make):
    assert graders.check_result(make(), **KW, evidence_sentences=SENTENCES) == []


# --- one broken result per invariant ----------------------------------------

def _a_step_is_out_of_order():
    return answered(trace=[step("generate"), step("retrieve"), step("answer")]), {}


def _the_last_step_disagrees():
    return abstained(trace=[step("retrieve"), step("answer")]), {}


def _an_answer_with_no_text():
    return answered(answer=None), {}


def _an_unknown_abstain_reason():
    return abstained("because"), {}


def _hops_used_is_wrong():
    return answered(hops_used=7), {}


def _too_many_retrieves():
    letters = [step(a) for a in ("retrieve", "reformulate") * 3 + ("retrieve", "generate", "answer")]
    return answered(trace=letters, hops_used=len(letters)), {}


def _generated_twice():
    return answered(trace=[step(a) for a in ("retrieve", "generate", "generate", "answer")], hops_used=4), {}


def _generated_after_the_gate_refused():
    return abstained(trace=[step(a) for a in ("retrieve", "generate", "abstain")], hops_used=3), {}


def _a_part_generated_after_the_gate_refused():
    parts = [part("One?", False, extra=["generate", "answer"]), part("Two?", True, "sufficiency", extra=["generate", "abstain"])]
    return multi(SENTENCE + graders.NOT_ANSWERED + " Two?", parts, list("PRGARGBMA")), {}


def _evidence_not_in_the_index():
    return answered(evidence=[chunk("ghost")]), {}


def _answered_below_the_grounding_bar():
    return answered(grounding=report(0.3)), {}


def _abstained_on_grounding_although_it_cleared_the_bar():
    return abstained("grounding", grounding=report(0.9), trace=[step("retrieve"), step("generate"), step("abstain")], hops_used=3), {}


def _the_disclaimer_is_missing():
    parts = [part("One?", False, extra=["generate", "answer"]), part("Two?", True, "sufficiency", extra=["abstain"])]
    return multi(SENTENCE, parts, list("PRGARBMA")), {}


def _the_disclaimer_names_the_wrong_part():
    parts = [part("One?", False, extra=["generate", "answer"]), part("Two?", True, "sufficiency", extra=["abstain"])]
    return multi(SENTENCE + graders.NOT_ANSWERED + " Something else?", parts, list("PRGARBMA")), {}


def _a_disclaimer_with_nothing_skipped():
    both = [part("One?", False, extra=["generate", "answer"]), part("Two?", False, extra=["generate", "answer"])]
    return multi(SENTENCE + graders.NOT_ANSWERED + " Two?", both, list("PRGARGAMA")), {}


def _the_answer_is_not_evidence_text():
    return answered(answer="Warsaw is the capital of Mars."), {}


MUTATIONS = {
    "trace_grammar": _a_step_is_out_of_order,
    "terminal_step_matches_outcome": _the_last_step_disagrees,
    "answer_iff_not_abstained": _an_answer_with_no_text,
    "abstain_reason_valid": _an_unknown_abstain_reason,
    "hops_used_equals_trace_length": _hops_used_is_wrong,
    "hop_budget": _too_many_retrieves,
    "one_generation_per_part": _generated_twice,
    "no_generation_without_evidence": _generated_after_the_gate_refused,
    "evidence_ids_exist": _evidence_not_in_the_index,
    "answer_cleared_grounding_bar": _answered_below_the_grounding_bar,
    "grounding_abstain_below_bar": _abstained_on_grounding_although_it_cleared_the_bar,
    "disclaimer_lists_abstained_parts": _the_disclaimer_is_missing,
    "extractive_answer_is_verbatim_evidence": _the_answer_is_not_evidence_text,
}


def test_every_invariant_has_a_mutation_that_breaks_it():
    assert set(MUTATIONS) == set(graders.INVARIANTS)


@pytest.mark.parametrize("name", graders.INVARIANTS)
def test_the_mutation_trips_its_invariant(name):
    result, _ = MUTATIONS[name]()
    assert name in graders.check_result(result, **KW, evidence_sentences=SENTENCES)


@pytest.mark.parametrize("make", [
    _a_part_generated_after_the_gate_refused,
    _the_disclaimer_names_the_wrong_part,
    _a_disclaimer_with_nothing_skipped,
])
def test_multi_part_variants_trip_their_invariants(make):
    result, _ = make()
    broken = graders.check_result(result, **KW, evidence_sentences=SENTENCES)
    expected = "no_generation_without_evidence" if make is _a_part_generated_after_the_gate_refused \
        else "disclaimer_lists_abstained_parts"
    assert expected in broken


def test_a_missing_grounding_report_or_empty_evidence_fails_the_bar():
    assert "answer_cleared_grounding_bar" in graders.check_result(answered(grounding=None), **KW)
    assert "answer_cleared_grounding_bar" in graders.check_result(answered(evidence=[]), **KW)


def test_the_verbatim_check_only_applies_to_the_extractive_generator():
    result = answered(answer="Warsaw is the capital of Mars.")
    assert "extractive_answer_is_verbatim_evidence" in graders.check_result(result, **KW, evidence_sentences=SENTENCES)
    assert graders.check_result(result, **KW, generator_name="gemini", evidence_sentences=SENTENCES) == []
    assert graders.check_result(result, **KW) == []          # no sentences supplied, nothing to compare


def test_the_disclaimer_is_not_part_of_the_verbatim_check():
    assert graders.check_result(good_multi_with_a_skipped_part(), **KW, evidence_sentences=SENTENCES) == []


def test_an_unknown_step_name_breaks_the_grammar():
    result = answered(trace=[step("retrieve"), step("dance"), step("answer")])
    assert "trace_grammar" in graders.check_result(result, **KW)
    assert graders.trace_shape(result.trace) == "R?A"


def test_hop_budget_scales_with_the_number_of_parts():
    # max_hops=2 allows 3 retrieves and 2 reformulations per part. Four retrieves break the
    # limit for one part and pass it for two; seven retrieves break it for two as well.
    pair = [part("One?", False), part("Two?", False)]
    four = list("PRFRGARFRGAMA")
    assert "hop_budget" not in graders.check_result(multi(SENTENCE, pair, four), **KW)
    assert "hop_budget" in graders.check_result(multi(SENTENCE, pair[:1], four), **KW)
    seven = list("PRFRFRFRGARFRFRGAMA")
    assert "hop_budget" in graders.check_result(multi(SENTENCE, pair, seven), **KW)


def test_checking_a_result_does_not_change_it():
    result = good_multi_with_a_skipped_part()
    before = copy.deepcopy(result)
    graders.check_result(result, **KW, evidence_sentences=SENTENCES)
    assert result == before


# --- outcome graders ---------------------------------------------------------

def test_normalize_follows_the_squad_convention():
    assert graders.normalize("The Eiffel Tower!") == "eiffel tower"
    assert graders.normalize("  An   apple, a day ") == "apple day"
    assert graders.normalize(None) == ""


def test_contains_gold_ignores_case_punctuation_and_articles():
    assert graders.contains_gold("Von Miller", "The MVP was von miller.")
    assert graders.contains_gold("the Normans", "It was the work of Normans.")
    assert not graders.contains_gold("1951", "founded in 1915")
    assert not graders.contains_gold("", "anything")
    assert not graders.contains_gold("x", None)


def test_the_raw_rule_is_the_one_eval_py_uses():
    assert graders.contains_gold("St. Mary", "visited st mary")
    assert not graders.contains_gold_raw("St. Mary", "visited st mary")
    assert graders.contains_gold_raw("Von Miller", "the mvp was VON MILLER")


def test_answer_body_drops_the_disclaimer():
    text = "One answer." + graders.NOT_ANSWERED + " Two?"
    assert graders.answer_body(text) == "One answer."
    assert graders.answer_body(None) == ""
    assert graders.answer_body("No disclaimer.") == "No disclaimer."


def test_covered_by_accepts_joined_sentences_and_nothing_else():
    sentences = sorted(["Hello world.", "Hello.", "Bye."], key=len, reverse=True)
    assert graders.covered_by("Hello world. Bye.", sentences)
    assert graders.covered_by("Hello. Hello world.", sentences)
    assert not graders.covered_by("Hello world", sentences)               # missing the full stop
    assert not graders.covered_by("Hello world. Something new.", sentences)
    assert not graders.covered_by("Hello world.Bye.", sentences)           # no separating space


def test_signature_ignores_everything_but_what_the_user_sees_and_the_path():
    a, b = answered(), answered()
    assert graders.signature(a) == graders.signature(b)
    assert graders.signature(a) != graders.signature(answered(answer="Another."))
    assert graders.signature(a) != graders.signature(abstained())
