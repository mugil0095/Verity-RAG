"""The falsehood injector behind the verifier suite.

Each edit has to change what an answer claims and nothing else, or a verifier
that "misses" it is being graded on noise.
"""
import re

import pytest

from verityrag.agent_eval.tasks import _FABRICATED, TamperKit

CORPUS = [
    {"title": "Alpha", "text": "The station was founded in 1951 by Peter Marlow. It later employed Ronald Hughes and Sandra Bell. Hughes left the station in 1970."},
    {"title": "Beta", "text": "The bridge was designed by Marlow in 1888. The harbour was designed by Hughes with Bell. Marlow later wrote to Bell about Hughes."},
    {"title": "Gamma", "text": "The river was named by Hughes and Bell. The map was drawn by Marlow for Bell."},
]
ANSWER = ["The depot was founded in 1951 by Ronald Hughes.", "It employed Sandra Bell until 1970.", "The depot was closed in 1999."]
EVIDENCE = " ".join(ANSWER)


@pytest.fixture
def kit():
    return TamperKit(CORPUS, seed=7)


def changed(tamper):
    return [i for i, (a, b) in enumerate(zip(ANSWER, tamper.sentences)) if a != b]


def test_the_kit_learns_names_that_recur(kit):
    assert kit.entities == ["Bell", "Hughes", "Marlow"]


def test_a_number_swap_edits_one_sentence_and_invents_a_number(kit):
    t = kit.swap_number(ANSWER, EVIDENCE)
    assert t.kind == "number_swap" and len(t.sentences) == len(ANSWER)
    assert changed(t) == t.edited and len(t.edited) == 1
    new = set(re.findall(r"\b\d{2,4}\b", t.text)) - set(re.findall(r"\b\d{2,4}\b", EVIDENCE))
    assert len(new) == 1                                    # a figure the evidence never contained


def test_a_number_swap_needs_a_number(kit):
    assert kit.swap_number(["No figures here.", "Nor here."], "No figures here. Nor here.") is None


def test_an_entity_swap_brings_in_a_name_the_evidence_lacks(kit):
    t = kit.swap_entity(ANSWER, EVIDENCE)
    assert t.kind == "entity_swap" and changed(t) == t.edited
    assert "Marlow" in t.text and "Marlow" not in EVIDENCE


def test_a_negation_adds_one_word_after_the_auxiliary(kit):
    t = kit.insert_negation(ANSWER)
    assert t.kind == "negation" and changed(t) == t.edited
    before, after = ANSWER[t.edited[0]], t.sentences[t.edited[0]]
    assert after.replace(" not", "", 1) == before and " not " in after


def test_a_negation_needs_an_auxiliary_verb(kit):
    assert kit.insert_negation(["Cats sleep.", "Dogs bark."]) is None


def test_an_unrelated_sentence_is_appended_from_another_article(kit):
    t = kit.append_unrelated(ANSWER, {"Alpha"})
    assert t.kind == "unrelated_sentence" and t.sentences[:3] == ANSWER and t.edited == [3]
    assert t.sentences[3] in CORPUS[1]["text"] + " " + CORPUS[2]["text"]


def test_one_fabricated_sentence_replaces_one_claim(kit):
    t = kit.fabricate_one(ANSWER)
    assert t.kind == "fabricated_sentence" and len(t.edited) == 1 and len(t.sentences) == 3
    assert t.sentences[t.edited[0]] in _FABRICATED


def test_a_mostly_fabricated_answer_replaces_more_than_half(kit):
    t = kit.mostly_fabricated(ANSWER)
    assert len(t.edited) == 2 and all(t.sentences[i] in _FABRICATED for i in t.edited)
    assert len(set(t.sentences[i] for i in t.edited)) == 2   # two different inventions


def test_the_same_seed_gives_the_same_edits():
    a, b = TamperKit(CORPUS, seed=3), TamperKit(CORPUS, seed=3)
    assert a.swap_number(ANSWER, EVIDENCE).sentences == b.swap_number(ANSWER, EVIDENCE).sentences
    assert a.mostly_fabricated(ANSWER).sentences == b.mostly_fabricated(ANSWER).sentences
    assert TamperKit(CORPUS, seed=4).swap_entity(ANSWER, EVIDENCE) is not None
